/// @file gz_log.h
/// @brief Minimal gzip CSV writer for the K6 logs (kf_log/DIR). Header-only, zlib.
#pragma once

#include <zlib.h>
#include <cstdarg>
#include <cstdio>
#include <string>

namespace umap {

/// One gzip-compressed CSV file. Not opened (and all writes are no-ops) when the
/// directory is empty. The file is closed in the destructor, so a normal ROS
/// shutdown (SIGINT -> ros::shutdown -> spin returns -> node object destroyed)
/// finishes the gzip stream. flush() makes the written rows readable if the
/// process is killed.
class GzCsv {
public:
    GzCsv() {}
    ~GzCsv() { close(); }
    GzCsv(const GzCsv&) = delete;
    GzCsv& operator=(const GzCsv&) = delete;

    /// Open `<dir>/<name>` (name includes ".csv.gz") and write the header row. Returns false on failure.
    bool open(const std::string& dir, const std::string& name, const std::string& header) {
        close();
        if (dir.empty()) return false;
        const std::string path = dir + "/" + name;
        f_ = gzopen(path.c_str(), "wb");
        if (!f_) {
            std::fprintf(stderr, "[gz_log] cannot open %s\n", path.c_str());
            return false;
        }
        gzputs(f_, header.c_str());
        gzputc(f_, '\n');
        return true;
    }

    bool isOpen() const { return f_ != nullptr; }

    /// printf-style row; the caller supplies the trailing newline.
    void row(const char* fmt, ...) {
        if (!f_) return;
        char buf[1024];
        va_list ap;
        va_start(ap, fmt);
        int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        if (n > 0) gzwrite(f_, buf, static_cast<unsigned>(n < static_cast<int>(sizeof(buf)) ? n : sizeof(buf) - 1));
    }

    void flush() { if (f_) gzflush(f_, Z_SYNC_FLUSH); }

    void close() {
        if (f_) { gzclose(f_); f_ = nullptr; }
    }

private:
    gzFile f_ = nullptr;
};

}  // namespace umap
