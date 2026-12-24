// For the tests that include chat/conv_disk.c: a disk that refuses a file's last write, which is seen only when the
// file is closed. Included before chat/conv_disk.c, so that its open and close go through these. With close_fail set,
// the next close of a file opened for writing fails (after the file is closed), once.
#ifndef CLOSE_FAIL_H
#define CLOSE_FAIL_H
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <fcntl.h>
#include <stdarg.h>

static int close_fail, close_written[256];
static int test_open(const char* path, int flags, ...) {
    int mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = va_arg(ap, int);
        va_end(ap);
    }
    int fd = open(path, flags, mode);
    if (fd >= 0 && fd < 256) close_written[fd] = (flags & (O_WRONLY | O_RDWR)) != 0;
    return fd;
}
static int test_close(int fd) {
    int r = close(fd), written = fd >= 0 && fd < 256 && close_written[fd];
    if (written && close_fail) return close_fail = 0, -1;
    return r;
}
#define open test_open
#define close test_close
#endif
