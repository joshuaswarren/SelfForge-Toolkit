#pragma once
#include <string>
#include <vector>

struct ArgInfo {
  int buffer_index = -1;   // [[buffer(N)]], or -1 when not a buffer arg
  std::string name;
  std::string addr_space;  // device | constant | threadgroup | ""
};

struct KernelSig {
  std::string name;
  std::vector<ArgInfo> args;
};

// Extract the first `kernel void <name>(...)` signature from Metal source.
KernelSig parse_kernel_sig(const std::string& src);

// True when the buffer indices seen are exactly 0..n-1 (any arg order).
bool check_contiguous(const std::vector<int>& indices);

// Collect just the buffer indices from a parsed signature.
std::vector<int> buffer_indices(const KernelSig& sig);
