#include "harness.h"

int main(int argc, char **argv) {
  const char *filter = argc > 1 ? argv[1] : "";
  return ::testing::RunAll(filter);
}
