#!/home/patrick/miniconda3/envs/fastsam/bin/python3
"""
CLIP process node, for parallel processing of images using FastSAM.
"""

import sys
import os
import gzip
import queue
import threading
import time
import rospy
import cv2
import numpy as np
import torch
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from umap.msg import BoundingBoxes2D, BoundingBoxes3D, SegmentedImage, MultiImageFeatures, Obstacles, RematchStatistics

from config_manager import ExtractorConfig
from stampbuf import StampImageBuffer, StampStats
from model_manager import ModelManager
from utils import ImageProcessor, ColorGenerator
from node_helpers import (
    convert_image_message,
    build_obstacles_message,
)

class FeatureDump:
    """Optional (~dump_backbones, ~dump_dir): for every crop the node extracts, also run each listed backbone on the same crop and
    append one row per (message stamp, detection index) to <dump_dir>/feat_<backbone>.csv.gz.
    Row: stamp (%.6f, as in the fine-stage K6 logs), idx (index in the Obstacles message = K6 cand_idx), box_id, box_x, box_y,
    box_w, box_h, meas_x, meas_y, meas_z (verification columns), dim, feat (space-separated L2-normalised floats).
    A detection whose ROI is invalid (placeholder feature) has no row. The node's published feature is not touched."""

    def __init__(self, model_manager, backbones, out_dir):
        self.mm = model_manager
        self.names = list(backbones)
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        model_manager.init_dump_backbones(self.names)
        self.files = {n: gzip.open(os.path.join(out_dir, "feat_%s.csv.gz" % n), "wt", compresslevel=4) for n in self.names}
        for f in self.files.values():
            f.write("stamp,idx,box_id,box_x,box_y,box_w,box_h,meas_x,meas_y,meas_z,dim,feat\n")
        self.n_msgs = 0
        self.n_rows = 0
        self.failed = False
        self.q = queue.Queue()
        self.th = threading.Thread(target=self._worker, daemon=True)
        self.th.start()
        rospy.on_shutdown(self.close)

    def write(self, msg, roi_data, boost):
        """Called from the node callback: only copies the crops and builds the row prefixes; the extra backbones run in a worker thread
        (a synchronous dump made the callback 5x slower and the publisher queue dropped 22 % of the frames)."""
        if self.failed:
            return
        try:
            stamp = msg.header.stamp.to_sec()
            n = len(msg.box_ids)
            has_meas = len(msg.meas_x) >= n and len(msg.meas_y) >= n and len(msg.meas_z) >= n
            prefixes = []
            for (i, box_id, _) in roi_data:
                mx = ("%.6f,%.6f,%.6f" % (msg.meas_x[i], msg.meas_y[i], msg.meas_z[i])) if has_meas else ",,"
                bx = ("%d,%d,%d,%d" % (msg.box_x[i], msg.box_y[i], msg.box_width[i], msg.box_height[i])) \
                    if i < len(msg.box_x) and i < len(msg.box_width) else ",,,"
                prefixes.append("%.6f,%d,%d,%s,%s" % (stamp, i, box_id, bx, mx))
            self.q.put((prefixes, [np.array(d[2], copy=True) for d in roi_data], boost))
        except Exception as e:
            self.failed = True
            rospy.logerr("[dump] feature dump disabled after error: %s" % e)

    def _worker(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            prefixes, rois, boost = item
            try:
                if self.failed:
                    continue
                feats = self.mm.extract_dump_features(rois, boost)
                for n in self.names:
                    F = feats[n]
                    if F is None:
                        raise RuntimeError("backbone %s returned no features" % n)
                    for k, pre in enumerate(prefixes):
                        self.files[n].write("%s,%d,%s\n" % (pre, F.shape[1], " ".join("%.8g" % v for v in F[k])))
                    self.files[n].flush()
                self.n_msgs += 1
                self.n_rows += len(prefixes)
                if self.n_msgs % 200 == 0:
                    rospy.loginfo("[dump] %d msgs, %d crops, queue %d; %s" % (self.n_msgs, self.n_rows, self.q.qsize(), self.mem_str()))
            except Exception as e:
                self.failed = True
                rospy.logerr("[dump] feature dump disabled after error: %s" % e)

    def mem_str(self):
        if not torch.cuda.is_available():
            return "cpu"
        return "cuda peak allocated %.0f MiB, peak reserved %.0f MiB" % (
            torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20)

    def close(self):
        self.q.put(None)           # drain the queue, then stop the worker
        self.th.join(timeout=300)
        for f in self.files.values():
            try:
                f.close()
            except Exception:
                pass
        try:
            with open(os.path.join(self.dir, "dump_meta.txt"), "w") as m:
                m.write("backbones=%s\nmsgs=%d\ncrops=%d\nfailed=%s\n%s\n" % (",".join(self.names), self.n_msgs, self.n_rows, self.failed, self.mem_str()))
        except Exception:
            pass


class ParaClipNode:
    def __init__(self):
        # Initialize configuration
        self.config = ExtractorConfig()
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        rospy.loginfo(f"Using device: {self.device}")

        # Initialize components
        self.bridge = CvBridge()
        self.model_manager = ModelManager(self.config)
        self.image_processor = ImageProcessor(self.config)
        self.color_generator = ColorGenerator(self.config.MAX_COLORS)
        
        # crop_mode (private param, default bbox = shipped preprocessing): maskfill_letterbox applies to the DINO / ResNet path only (crop_ops.py)
        self.letterbox = (self.config.CROP_MODE == "maskfill_letterbox")
        if self.letterbox and self.config.APPEARANCE_BACKBONE == "clip_vitb32":
            rospy.logwarn("crop_mode maskfill_letterbox is DINO/ResNet only; backbone is clip_vitb32, using bbox")
            self.letterbox = False
        rospy.loginfo("crop_mode: %s" % ("maskfill_letterbox" if self.letterbox else "bbox"))

        # Optional feature dump (off unless ~dump_backbones and ~dump_dir are set)
        self.dump = None
        if self.config.DUMP_BACKBONES and self.config.DUMP_DIR:
            self.dump = FeatureDump(self.model_manager, self.config.DUMP_BACKBONES, self.config.DUMP_DIR)
            rospy.loginfo("[dump] backbones %s -> %s" % (list(self.config.DUMP_BACKBONES), self.config.DUMP_DIR))

        # M2 (2026-11-25): the appearance crop is taken from the image whose stamp equals the Obstacles message stamp, from a small stamp-keyed buffer
        # (before: always the latest image, which is a later frame than the mask's whenever the pipeline is behind the camera).
        self.image_buf = StampImageBuffer(int(rospy.get_param('~image_buffer_size', 30)))
        self.stamp_stats = StampStats()
        self.stamp_log_every = 100
        rospy.on_shutdown(lambda: rospy.loginfo(self.stamp_stats.line()))

        # ROS interface
        self._setup_ros_interface()
        
        # State
        self.current_image = None
        
        # Parallel results
        self.to_publish = None 

        self.current_time = time.time()
        rospy.loginfo("ParaClipNode initialized successfully")

    def _setup_ros_interface(self):
        """Setup ROS subscribers and publishers"""
        # Subscribers
        image_topic = rospy.get_param('~image_topic', '/camera/rgb/image_raw')
        # buff_size must exceed one serialized frame (640x480x3 ~= 900KB), else
        # rospy's default 64KB socket buffer backs up and image frames accumulate,
        # growing latency without bound. Matches para_samnode.py fix.
        self.image_sub = rospy.Subscriber(image_topic, Image, self._handle_image_message,
                                          queue_size=1, buff_size=2**24)
        # M2: bounded queue (rospy default is unbounded: when CLIP is slower than the coarse stage the backlog, and so the latency, grows without limit).
        # 5 messages = 0.4 s of backlog at 12 Hz, 0.17 s at 30 Hz; rospy drops the OLDEST when full. Only reached when CLIP is slower than the message rate.
        self.obstacles_sub = rospy.Subscriber(
            'tracker/dynamic_obstacles', Obstacles, self._process_dynamic_obstacles,
            queue_size=int(rospy.get_param('~obstacle_queue_size', 5)))
        
        # Publishers
        self.obstacles_pub = rospy.Publisher(
            '/model_output/obstacles_clip', Obstacles, queue_size=10)
        self.statistics_pub = rospy.Publisher(
            '/rematch_statistics_clip', RematchStatistics, queue_size=10)

        
    def _handle_image_message(self, image_msg):
        """Handle incoming image messages"""
        img = convert_image_message(self.bridge, image_msg)
        if img is not None:
            self.current_image = img
            self.image_buf.put(image_msg.header.stamp.to_nsec(), img)
            rospy.logdebug("Received image message")
    
    def _process_dynamic_obstacles(self, obstacles_msg):
        """Process dynamic obstacles and extract features"""
        # rospy.loginfo("Processing dynamic obstacles")
        
        if not obstacles_msg.box_ids:
            # Frame clock (2026-11-27): a frame with no dynamic obstacle is forwarded as an empty message with its own stamp, so the fine tracker
            # predicts and ages its tracks on every frame (SORT convention: update on every frame, with empty detections too). Dropping it froze
            # the fine tracker's lifecycle whenever no dynamic obstacle was in view: its tracks never aged out and a returning person could be
            # re-associated to an id lost seconds earlier. No image work is needed for an empty frame.
            self.obstacles_pub.publish(obstacles_msg)
            return

        if self.current_image is None:
            rospy.logwarn("No current image available")
            return
        
        try:
            # M2: image of the message's own stamp (exact), else the nearest older one (logged and counted)
            stamp_ns = obstacles_msg.header.stamp.to_nsec()
            image, kind, used = self.image_buf.lookup(stamp_ns)
            _, latest_stamp = self.image_buf.latest()
            if image is None:
                image = self.current_image
            self.stamp_stats.add(kind, used, latest_stamp, len(obstacles_msg.box_ids))
            if kind != 'exact':
                rospy.logwarn_throttle(5.0, "[M2] no image with stamp %.6f buffered, used %s image %s (buffer %d)" % (
                    stamp_ns * 1e-9, kind, "%.6f" % (used * 1e-9) if used is not None else "latest", len(self.image_buf)))
            if self.stamp_stats.msgs % self.stamp_log_every == 0:
                rospy.loginfo(self.stamp_stats.line())

            # Extract features from all ROIs
            extracted_features, valid_rois, masks, processing_stats, binary_mask = self._extract_features_from_obstacles(
                obstacles_msg, image)

            # Publish all results
            self._publish_results(obstacles_msg=obstacles_msg, features=extracted_features, 
                                processing_stats=processing_stats, binary_mask=binary_mask)
            
        except Exception as e:
            rospy.logerr(f"Obstacle processing failed: {e}")

    def _extract_features_from_obstacles(self, obstacles_msg, image=None):
        """Extract features from all obstacle ROIs (batch CLIP processing)"""
        if image is None:
            image = self.current_image
        rospy.loginfo(f"Time from last processing: {time.time() - self.current_time:.3f}s")
        self.current_time = time.time()

        processing_stats = {
            'clip_time': 0.0,
            'sam_time': 0.0,
            'processed_count': 0,
            'preprocess_time': 0.0,
            'postprocess_time': 0.0,
            'total_time': 0.0,
        }

        rospy.loginfo(f"Processing {len(obstacles_msg.box_ids)} obstacles")
        time_start = time.time()

        # Phase 1: extract masks and ROIs for all obstacles. Keep the original
        # obstacle index so output features stay aligned with box_ids.
        roi_data = []  # (index, box_id, roi) roi = mask bbox crop (validity test, feature dump)
        lb_crops = []  # crop_mode maskfill_letterbox: the 224x224 crop of each roi_data entry
        masks = []
        for i, box_id in enumerate(obstacles_msg.box_ids):
            try:
                mask = self.bridge.imgmsg_to_cv2(obstacles_msg.mask[i], "passthrough")
                masks.append(mask)

                roi = self.image_processor.extract_roi_from_mask(
                    image, mask, self.config.FOREGROUND_ONLY)

                if not self.image_processor.is_valid_roi(roi):
                    rospy.logdebug(f"Invalid ROI for box_id {box_id}")
                    continue

                roi_data.append((i, box_id, roi))
                if self.letterbox:
                    lb_crops.append(self.image_processor.extract_crop(image, mask, "maskfill_letterbox"))

            except Exception as e:
                rospy.logerr(f"ROI extraction failed for box_id {box_id}: {e}")
                masks.append(np.zeros((1, 1), dtype=np.uint8))
                continue

        processing_stats['preprocess_time'] = time.time() - time_start

        # Phase 2: batch CLIP inference (single GPU forward pass). The
        # downstream rematch node indexes features by box_ids index, so every
        # obstacle must get one feature entry even if its ROI was invalid.
        dummy_feature = np.array([1.0, 1.0, 1.0])
        features = [dummy_feature.copy() for _ in obstacles_msg.box_ids]
        valid_rois = []
        if roi_data and self.config.RUN_CLIP:
            batch_rois = lb_crops if self.letterbox else [d[2] for d in roi_data]
            clip_start = time.time()
            batch_features = self.model_manager.extract_appearance_features_batch(
                batch_rois, boost=self.config.BOOST_CLIP, letterboxed=self.letterbox)
            clip_time = time.time() - clip_start
            processing_stats['clip_time'] = clip_time

            if batch_features is not None:
                for idx, feat in enumerate(batch_features):
                    original_idx = roi_data[idx][0]
                    features[original_idx] = feat
                    valid_rois.append(roi_data[idx][2])
                    processing_stats['processed_count'] += 1
            if self.dump is not None:
                self.dump.write(obstacles_msg, roi_data, self.config.BOOST_CLIP)
        elif roi_data:
            # RUN_CLIP disabled — return dummy features
            for _, _, roi in roi_data:
                valid_rois.append(roi)
                processing_stats['processed_count'] += 1

        binary_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        time_end = time.time()
        total_time = time_end - time_start
        processing_stats['total_time'] = total_time
        processing_stats['postprocess_time'] = max(
            0.0, total_time - processing_stats['preprocess_time'] - processing_stats['clip_time'])
        rospy.loginfo(f"Successfully processed {processing_stats['processed_count']} obstacles in {total_time:.3f}s")

        return features, valid_rois, masks, processing_stats, binary_mask
    
    def _create_mask_debug_visualization(self, obstacles_msg, masks):
        """Create debug visualization for masks"""
        try:
            # Prepare box information for visualization
            boxes = []
            for i in range(len(obstacles_msg.box_ids)):
                box = (obstacles_msg.box_x[i], obstacles_msg.box_y[i], 
                      obstacles_msg.box_width[i], obstacles_msg.box_height[i])
                boxes.append(box)
            
            # Create mask visualization
            mask_debug_image = self.image_processor.create_mask_visualization(
                self.current_image, masks, obstacles_msg.box_ids, boxes)
            
            return mask_debug_image
            
        except Exception as e:
            rospy.logerr(f"Mask debug visualization creation failed: {e}")
            return None
        
    def _publish_results(self, obstacles_msg, features, processing_stats, binary_mask):
        """Publish all processing results"""
        try:
            # Publish processed obstacles with features
            processed_obstacles = self._create_obstacles_message(
                obstacles_msg, features, binary_mask)
            # rospy.loginfo(f"raw binary mask non zero zones: {np.count_nonzero(binary_mask.data)}")
            # rospy.loginfo(f"binary mask in processed obstacles non zero zones: {np.count_nonzero(processed_obstacles.binary_mask.data)}")
            self.obstacles_pub.publish(processed_obstacles)
            
            # Publish rematch statistics
            stats_msg = RematchStatistics()
            stats_msg.header = obstacles_msg.header
            stats_msg.node_name = 'clip'
            n = processing_stats.get('processed_count', 0)
            stats_msg.obstacle_count = n
            stats_msg.total_time = processing_stats.get('total_time', 0.0)
            stats_msg.model_time = processing_stats.get('clip_time', 0.0)
            stats_msg.preprocess_time = processing_stats.get('preprocess_time', 0.0)
            stats_msg.postprocess_time = processing_stats.get('postprocess_time', 0.0)
            stats_msg.avg_model_time_per_obstacle = (
                stats_msg.model_time / n if n > 0 else 0.0)
            stats_msg.sync_wait_time = 0.0
            # end-to-end latency: now - message stamp
            try:
                stats_msg.e2e_latency = rospy.Time.now().to_sec() - obstacles_msg.header.stamp.to_sec()
            except Exception:
                stats_msg.e2e_latency = 0.0
            self.statistics_pub.publish(stats_msg)

            # Log processing statistics
            rospy.loginfo(
                f"CLIP: total={stats_msg.total_time:.3f}s  "
                f"model={stats_msg.model_time:.3f}s  "
                f"pre={stats_msg.preprocess_time:.3f}s  "
                f"obstacles={n}"
            )
            
        except Exception as e:
            rospy.logerr(f"Result publishing failed: {e}")

    def _create_obstacles_message(self, original_msg, features, binary_mask):
        """Create obstacles message with extracted features and binary mask"""
        return build_obstacles_message(original_msg, features, binary_mask=binary_mask)
    



def update_params(ExtractorConfig):
    """Update parameters from ROS parameter server"""
    ExtractorConfig.PARALLEL = rospy.get_param('~parallel', ExtractorConfig.PARALLEL)
    ExtractorConfig.FOREGROUND_ONLY = rospy.get_param('~foreground_only', ExtractorConfig.FOREGROUND_ONLY)
    ExtractorConfig.BOOST_CLIP = rospy.get_param('~boost_clip', ExtractorConfig.BOOST_CLIP)
    ExtractorConfig.RUN_SAM = rospy.get_param('~run_sam', ExtractorConfig.RUN_SAM)
    ExtractorConfig.RUN_CLIP = rospy.get_param('~run_clip', ExtractorConfig.RUN_CLIP)
    ExtractorConfig.SAM_CONFIDENCE = rospy.get_param('~sam_confidence', ExtractorConfig.SAM_CONFIDENCE)
    ExtractorConfig.SAM_IOU = rospy.get_param('~sam_iou', ExtractorConfig.SAM_IOU)
    ExtractorConfig.SAM_IMAGE_SIZE = rospy.get_param('~sam_image_size', ExtractorConfig.SAM_IMAGE_SIZE)
    ExtractorConfig.MAX_ROI_SIZE = rospy.get_param('~max_roi_size', ExtractorConfig.MAX_ROI_SIZE)
    ExtractorConfig.MIN_ROI_WIDTH = rospy.get_param('~min_roi_width', ExtractorConfig.MIN_ROI_WIDTH)
    ExtractorConfig.MIN_ROI_HEIGHT = rospy.get_param('~min_roi_height', ExtractorConfig.MIN_ROI_HEIGHT)
    ExtractorConfig.ENABLE_MASK_DEBUG = rospy.get_param('~enable_mask_debug', ExtractorConfig.ENABLE_MASK_DEBUG)
    ExtractorConfig.APPEARANCE_BACKBONE = rospy.get_param('~appearance_backbone', ExtractorConfig.APPEARANCE_BACKBONE)
    ExtractorConfig.DINOV2_REPO = rospy.get_param('~dinov2_repo', ExtractorConfig.DINOV2_REPO)
    ExtractorConfig.DINOV2_WEIGHTS = rospy.get_param('~dinov2_weights', ExtractorConfig.DINOV2_WEIGHTS)
    ExtractorConfig.DINOV3_DIR = rospy.get_param('~dinov3_dir', ExtractorConfig.DINOV3_DIR)
    ExtractorConfig.RESNET50_WEIGHTS = rospy.get_param('~resnet50_weights', ExtractorConfig.RESNET50_WEIGHTS)
    db = rospy.get_param('~dump_backbones', '')   # list, or comma-separated string; empty = off
    if isinstance(db, str):
        db = [t.strip() for t in db.split(',') if t.strip()]
    ExtractorConfig.DUMP_BACKBONES = tuple(db)
    ExtractorConfig.DUMP_DIR = rospy.get_param('~dump_dir', '')
    ExtractorConfig.CROP_MODE = rospy.get_param('~crop_mode', ExtractorConfig.CROP_MODE)
    if ExtractorConfig.CROP_MODE not in ("bbox", "maskfill_letterbox"):
        raise ValueError(f"invalid ~crop_mode '{ExtractorConfig.CROP_MODE}', expected bbox or maskfill_letterbox")
    for b in ExtractorConfig.DUMP_BACKBONES:
        if b not in ExtractorConfig.APPEARANCE_BACKBONES:
            raise ValueError(f"invalid ~dump_backbones entry '{b}', expected a subset of {ExtractorConfig.APPEARANCE_BACKBONES}")
    if ExtractorConfig.APPEARANCE_BACKBONE not in ExtractorConfig.APPEARANCE_BACKBONES:
        raise ValueError(f"invalid ~appearance_backbone '{ExtractorConfig.APPEARANCE_BACKBONE}', "
                         f"expected one of {ExtractorConfig.APPEARANCE_BACKBONES}")

def main():
    """Main function"""
    try:
        rospy.init_node("feature_extractor", anonymous=True)
        try:
            update_params(ExtractorConfig)
        except ValueError as e:
            rospy.logfatal(str(e))
            sys.exit(1)
        extractor = ParaClipNode()

        rospy.loginfo("ParaClipNode node is running...")
        rospy.spin()
        
    except rospy.ROSInterruptException:
        rospy.loginfo("ParaClipNode node shutdown")
    except Exception as e:
        rospy.logerr(f"ParaClipNode node failed: {e}")


if __name__ == '__main__':
    main()
