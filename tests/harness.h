// Minimal test harness: no dependencies, because this machine has CLT and nothing else.
//
// Deliberately tiny. A test framework is not the interesting part of this; the interesting part is that the code
// under test is the same code the game runs (see src/gpu/callback_policy.h).
#pragma once

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace testing {

struct TestCase {
  const char *name;
  std::function<void()> body;
};

inline std::vector<TestCase> &Registry() {
  static std::vector<TestCase> registry;
  return registry;
}

inline int &Failures() {
  static int failures = 0;
  return failures;
}

inline const char *&CurrentTest() {
  static const char *current = "";
  return current;
}

struct Registrar {
  Registrar(const char *name, std::function<void()> body) { Registry().push_back({name, std::move(body)}); }
};

inline void Fail(const char *file, int line, const std::string &what) {
  ++Failures();
  std::fprintf(stderr, "  FAIL %s:%d\n    %s\n    in %s\n", file, line, what.c_str(), CurrentTest());
}

inline int RunAll(const char *filter) {
  int ran = 0;
  for (const TestCase &test : Registry()) {
    if (filter && *filter && !std::strstr(test.name, filter))
      continue;
    const int before = Failures();
    CurrentTest() = test.name;
    try {
      test.body();
    } catch (const std::exception &e) {
      Fail(__FILE__, __LINE__, std::string("threw: ") + e.what());
    }
    ++ran;
    std::printf("%s %s\n", Failures() == before ? "ok  " : "FAIL", test.name);
  }
  std::printf("\n%d test(s), %d failure(s)\n", ran, Failures());
  return Failures() == 0 ? 0 : 1;
}

}  // namespace testing

#define TEST(name)                                                   \
  static void name();                                                \
  static ::testing::Registrar registrar_##name(#name, name);         \
  static void name()

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond))                                                                 \
      ::testing::Fail(__FILE__, __LINE__, "expected: " #cond);                    \
  } while (0)

#define CHECK_EQ(actual, expected)                                                                    \
  do {                                                                                                \
    const auto a_ = (actual);                                                                         \
    const auto e_ = (expected);                                                                       \
    if (!(a_ == e_))                                                                                  \
      ::testing::Fail(__FILE__, __LINE__,                                                             \
                      std::string(#actual " == " #expected ", got ") + std::to_string(a_) + " vs " +  \
                          std::to_string(e_));                                                        \
  } while (0)
