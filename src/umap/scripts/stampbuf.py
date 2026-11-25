"""Stamp-keyed image buffer for para_clipnode (M2, 2026-11-25). Pure Python, no ROS: the test is test_stampbuf.py.

The CLIP node used to crop the appearance patch from the LATEST image it had received, although the mask in the Obstacles message belongs to the image
of the message's own stamp. The buffer keeps the last `maxlen` images by stamp so the crop can be taken from the matching one.

lookup(stamp) -> (image, kind, used_stamp):
  'exact'  an image with exactly that stamp is buffered;
  'older'  no exact hit: the nearest OLDER buffered image (today's behaviour for a miss: the latest image is an older one in normal operation);
  'newer'  no exact hit and nothing older is buffered (the message stamp precedes the buffer): the nearest newer image;
  'none'   the buffer is empty: image None.
Stamps are any totally ordered keys (the node uses integer nanoseconds)."""
import threading
from collections import OrderedDict


class StampImageBuffer:
    def __init__(self, maxlen=30):
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self.maxlen = int(maxlen)
        self._d = OrderedDict()          # insertion order = arrival order
        self._lock = threading.Lock()    # image callback and obstacle callback run in different rospy threads

    def put(self, stamp, image):
        with self._lock:
            if stamp in self._d:
                del self._d[stamp]       # same stamp again: replace and treat as newest arrival
            self._d[stamp] = image
            while len(self._d) > self.maxlen:
                self._d.popitem(last=False)

    def latest(self):
        """(image, stamp) of the most recently ARRIVED image (what the node used before M2), or (None, None)."""
        with self._lock:
            if not self._d:
                return None, None
            k = next(reversed(self._d))
            return self._d[k], k

    def lookup(self, stamp):
        with self._lock:
            if not self._d:
                return None, 'none', None
            if stamp in self._d:
                return self._d[stamp], 'exact', stamp
            older = [k for k in self._d if k < stamp]
            if older:
                k = max(older)
                return self._d[k], 'older', k
            k = min(self._d)
            return self._d[k], 'newer', k

    def __len__(self):
        with self._lock:
            return len(self._d)


class StampStats:
    """Footprint of the M2 bug and of buffer misses. A message 'differs' when the image chosen for its stamp is not the latest-arrived image,
    i.e. when the old code would have cropped from another image; `crops_differ` counts the obstacles (mask entries) of those messages."""

    def __init__(self):
        self.msgs = 0
        self.msgs_differ = 0
        self.msgs_miss = 0               # kind != 'exact'
        self.crops = 0
        self.crops_differ = 0

    def add(self, kind, used_stamp, latest_stamp, n_crops):
        self.msgs += 1
        self.crops += n_crops
        if kind != 'exact':
            self.msgs_miss += 1
        if used_stamp != latest_stamp:
            self.msgs_differ += 1
            self.crops_differ += n_crops

    def line(self):
        return ("[M2] stamp-matched crops: msgs=%d crops=%d | msgs whose image differs from the latest one=%d (crops %d) | msgs with no exact-stamp image=%d"
                % (self.msgs, self.crops, self.msgs_differ, self.crops_differ, self.msgs_miss))
