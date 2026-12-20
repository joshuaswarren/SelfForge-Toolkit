#include "args.h"

#include <cctype>

static size_t find_matching(const std::string& s, size_t open, char l, char r) {
  int depth = 0;
  for (size_t i = open; i < s.size(); ++i) {
    if (s[i] == l) ++depth;
    if (s[i] == r && --depth == 0) return i;
  }
  return std::string::npos;
}

static std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\n");
  return s.substr(a, b - a + 1);
}

KernelSig parse_kernel_sig(const std::string& src) {
  KernelSig sig;
  const std::string kw = "kernel void";
  size_t k = src.find(kw);
  if (k == std::string::npos) return sig;
  size_t open = src.find('(', k + kw.size());
  sig.name = trim(src.substr(k + kw.size(), open - (k + kw.size())));
  size_t close = find_matching(src, open, '(', ')');
  std::string inside = src.substr(open + 1, close - open - 1);

  // Split top-level commas (none expected inside [[..]] but be safe).
  size_t start = 0;
  int bracket = 0;
  std::vector<std::string> args;
  for (size_t i = 0; i <= inside.size(); ++i) {
    char c = i < inside.size() ? inside[i] : ',';
    if (c == '[') ++bracket;
    if (c == ']') --bracket;
    if (c == ',' && bracket == 0) {
      args.push_back(trim(inside.substr(start, i - start)));
      start = i + 1;
    }
  }

  for (const std::string& a : args) {
    if (a.empty()) continue;
    ArgInfo info;
    size_t b = a.find("[[buffer(");
    if (b != std::string::npos) {
      size_t d0 = b + 9;  // strlen("[[buffer(")
      size_t d1 = a.find(')', d0);
      info.buffer_index = std::stoi(a.substr(d0, d1 - d0));
    }
    if (a.find("device ") != std::string::npos) info.addr_space = "device";
    else if (a.find("constant ") != std::string::npos) info.addr_space = "constant";
    else if (a.find("threadgroup ") != std::string::npos) info.addr_space = "threadgroup";
    size_t star = a.find_last_of("*&");
    size_t name_end = a.find("[[");
    info.name = trim(a.substr(star == std::string::npos ? 0 : star + 1,
                             (name_end == std::string::npos ? a.size() : name_end)
                             - (star == std::string::npos ? 0 : star + 1)));
    sig.args.push_back(info);
  }
  return sig;
}

std::vector<int> buffer_indices(const KernelSig& sig) {
  std::vector<int> out;
  for (const auto& a : sig.args)
    if (a.buffer_index >= 0) out.push_back(a.buffer_index);
  return out;
}
