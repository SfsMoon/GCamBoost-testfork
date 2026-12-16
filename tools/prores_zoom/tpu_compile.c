// Calls the Pixel on-device Edge TPU compiler (libedgetpu_tflite_compiler.so)
// on a plain .tflite and writes whatever it returns.
//
// Signature reverse-engineered from the vendor library (Pixel 8 Pro, 2026-12):
//   int CompileTfliteFlatbuffer2(int input_fd, size_t input_size,
//                                const void* serialized_options, size_t options_size,
//                                int flags,                 // legacy API passes 0
//                                int* out_fd, size_t* out_bytes,
//                                char** out_status_string); // "OK" on success
// serialized_options is a protobuf (empty = defaults).
//
// Build in Termux:  pkg install clang && clang -O2 -o tpu_compile tpu_compile.c -ldl
// Run:              ./tpu_compile model.tflite out.bin [libpath] [options.bin] [flags]
// Copy the library into $HOME first: dlopen of /vendor libs is blocked for app processes.

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef int (*compile2_fn)(int, size_t, const void*, size_t, int, int*, size_t*, char**);
typedef int (*filter_ver_fn)(void);

static void* read_file(const char* path, size_t* size) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return NULL;
  struct stat st;
  fstat(fd, &st);
  void* buf = malloc(st.st_size ? st.st_size : 1);
  size_t got = 0;
  while (got < (size_t)st.st_size) {
    ssize_t r = read(fd, (char*)buf + got, st.st_size - got);
    if (r <= 0) break;
    got += r;
  }
  close(fd);
  *size = got;
  return buf;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s in.tflite out.bin [lib.so] [options.pb] [flags]\n", argv[0]);
    return 2;
  }
  const char* lib = argc > 3 ? argv[3] : "./libedgetpu_tflite_compiler.so";
  void* h = dlopen(lib, RTLD_NOW);
  if (!h) {
    fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }
  compile2_fn compile2 = (compile2_fn)dlsym(h, "CompileTfliteFlatbuffer2");
  filter_ver_fn filter_ver = (filter_ver_fn)dlsym(h, "GetConverterOpFilterVersion");
  if (!compile2) {
    fprintf(stderr, "no CompileTfliteFlatbuffer2: %s\n", dlerror());
    return 1;
  }
  if (filter_ver) printf("GetConverterOpFilterVersion = %d\n", filter_ver());

  int in_fd = open(argv[1], O_RDONLY);
  if (in_fd < 0) {
    perror("open input");
    return 1;
  }
  struct stat st;
  fstat(in_fd, &st);

  size_t opt_size = 0;
  void* opts = NULL;
  if (argc > 4 && strcmp(argv[4], "-") != 0) opts = read_file(argv[4], &opt_size);
  static const char empty[1] = {0};
  if (!opts) opts = (void*)empty;
  int flags = argc > 5 ? atoi(argv[5]) : 0;

  int out_fd = -1;
  size_t out_bytes = 0;
  char* status = NULL;
  printf("compiling %s (%lld bytes), options %zu bytes, flags %d ...\n", argv[1],
         (long long)st.st_size, opt_size, flags);
  int rc = compile2(in_fd, (size_t)st.st_size, opts, opt_size, flags, &out_fd, &out_bytes, &status);
  printf("rc=%d status=\"%s\" out_fd=%d out_bytes=%zu\n", rc, status ? status : "(null)", out_fd,
         out_bytes);
  if (out_fd < 0 || out_bytes == 0) return rc ? rc : 1;

  void* p = mmap(NULL, out_bytes, PROT_READ, MAP_SHARED, out_fd, 0);
  if (p == MAP_FAILED) {
    // Fall back to pread.
    p = malloc(out_bytes);
    size_t got = 0;
    while (got < out_bytes) {
      ssize_t r = pread(out_fd, (char*)p + got, out_bytes - got, got);
      if (r <= 0) break;
      got += r;
    }
  }
  FILE* f = fopen(argv[2], "wb");
  if (!f) {
    perror("open output");
    return 1;
  }
  fwrite(p, 1, out_bytes, f);
  fclose(f);
  printf("wrote %s (%zu bytes)\n", argv[2], out_bytes);
  return rc;
}
