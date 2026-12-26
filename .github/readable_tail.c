// Keeps readable zeros behind every buffer of Mesa's software Vulkan driver.
//
// That driver (llvmpipe, seen in Mesa 26.2.4) runs the body of a loop once more after the loop has ended. No
// lane is active then, but it still loads through addresses that are the same for all lanes, such as the first
// value of the row behind the last one. Kernels use plain addresses, so nothing checks them, and every buffer
// is a mapping of its own. If nothing readable happens to follow it, the test crashes. GPUs leave the loop.
//
// CI preloads this into the tests: cc -shared -fPIC -o readable_tail.so readable_tail.c
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/types.h>

#define TAIL ((size_t)1 << 32) // Only addresses. Nobody writes there, so it takes no memory.

typedef void *map_fn(void *, size_t, int, int, int, off_t);

static void *map(void *at, size_t bytes, int access, int flags, int file, off_t offset) {
  static map_fn *next;
  if (!next)
    next = (map_fn *)dlsym(RTLD_NEXT, "mmap");
  // The driver shares all memory of buffers. Everything else stays as it is.
  if (at || (flags & MAP_TYPE) == MAP_PRIVATE)
    return next(at, bytes, access, flags, file, offset);
  int empty = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
  void *room = next(NULL, bytes + TAIL, PROT_READ, empty, -1, 0);
  if (room == MAP_FAILED)
    return next(at, bytes, access, flags, file, offset);
  return next(room, bytes, access, flags | MAP_FIXED, file, offset);
}

void *mmap(void *at, size_t bytes, int access, int flags, int file, off_t offset) {
  return map(at, bytes, access, flags, file, offset);
}

void *mmap64(void *at, size_t bytes, int access, int flags, int file, off_t offset) {
  return map(at, bytes, access, flags, file, offset);
}
