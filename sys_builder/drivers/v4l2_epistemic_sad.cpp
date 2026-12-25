#include <iostream>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <linux/videodev2.h>
#include <cmath>
#include <vector>
#include <cstdint>

int main() {
    int fd = open("/dev/video0", O_RDWR);
    if (fd == -1) {
        std::cerr << "Hardware Bind Failed: /dev/video0" << std::endl;
        return 1;
    }

    // 1. Negotiate V4L2 Buffer Allocation
    struct v4l2_requestbuffers req = {0};
    req.count = 1;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd, VIDIOC_REQBUFS, &req) == -1) {
        std::cerr << "V4L2: REQBUFS Failed. Camera locked by another process?" << std::endl;
        close(fd); return 1;
    }

    // 2. Query the exact memory offset from the kernel
    struct v4l2_buffer buf = {0};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = 0;
    if (ioctl(fd, VIDIOC_QUERYBUF, &buf) == -1) {
        std::cerr << "V4L2: QUERYBUF Failed." << std::endl;
        close(fd); return 1;
    }

    // 3. Zero-Copy Map the hardware buffer
    void* buffer = mmap(NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
    if (buffer == MAP_FAILED) {
        std::cerr << "V4L2: Memory Map Failed." << std::endl;
        close(fd); return 1;
    }

    // 4. Ignite the Optics (Stream On)
    int type = buf.type;
    if (ioctl(fd, VIDIOC_STREAMON, &type) == -1) {
        std::cerr << "V4L2: STREAMON Failed." << std::endl;
        munmap(buffer, buf.length); close(fd); return 1;
    }

    // 5. Capture Frame 1 (Dequeue, Sample, Requeue)
    ioctl(fd, VIDIOC_QBUF, &buf);
    ioctl(fd, VIDIOC_DQBUF, &buf);
    
    std::vector<uint8_t> frame1_sample(1024);
    uint8_t* pixels = static_cast<uint8_t*>(buffer);
    for(int i=0; i<1024; i++) frame1_sample[i] = pixels[i * (buf.length / 1024)];

    // 6. Capture Frame 2
    ioctl(fd, VIDIOC_QBUF, &buf);
    ioctl(fd, VIDIOC_DQBUF, &buf);

    // 7. Calculate Sum of Absolute Differences (SAD) for Motion
    long sad = 0;
    for(int i=0; i<1024; i++) {
        sad += std::abs(frame1_sample[i] - pixels[i * (buf.length / 1024)]);
    }

    // 8. Epistemic Verification
    if (sad > 500) { 
        std::cout << "SAD_TRIGGER_ACTIVE" << std::endl;
    } else {
        std::cout << "STATIC" << std::endl;
    }

    // 9. Graceful Apoptosis
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    munmap(buffer, buf.length);
    close(fd);
    return 0;
}
