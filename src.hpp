// Buddy Allocator implementation for ACMOJ 2199
// Implements fast aligned allocation using a lazy segment tree over min-block units.
// No STL used.

namespace sjtu {

class BuddyAllocator {
public:
  BuddyAllocator(int ram_size, int min_block_size)
      : ram_size_(ram_size), min_block_size_(min_block_size) {
    if (ram_size_ <= 0) ram_size_ = 0;
    if (min_block_size_ <= 0) min_block_size_ = 1;
    leaf_n_ = (min_block_size_ == 0) ? 0 : (ram_size_ / min_block_size_);
    // leaf_n_ is guaranteed to be power of two per problem statement
    height_ = 0;
    int t = leaf_n_;
    while (t > 1) {
      ++height_;
      t >>= 1;
    }
    // Allocate segment tree arrays of size 4*leaf_n_
    int cap = (leaf_n_ > 0) ? (leaf_n_ << 2) : 0;
    mask_ = (cap ? new unsigned int[cap] : nullptr);
    lazy_ = (cap ? new int[cap] : nullptr);
    depth_ = (cap ? new int[cap] : nullptr);

    if (cap) build(1, 0, leaf_n_, height_);
  }

  ~BuddyAllocator() {
    if (mask_) delete[] mask_;
    if (lazy_) delete[] lazy_;
    if (depth_) delete[] depth_;
  }

  int malloc(int size) {
    if (!valid_size(size) || leaf_n_ == 0) return -1;
    int b = size / min_block_size_; // length in leaf units (power of two)
    int d = log2i(b);
    if (!has_free_block(d)) return -1;
    int pos_leaf = find_first_block(1, 0, leaf_n_, height_, d);
    if (pos_leaf < 0) return -1;
    // Mark occupied
    range_assign(1, 0, leaf_n_, height_, pos_leaf, pos_leaf + b, 0);
    return pos_leaf * min_block_size_;
  }

  int malloc_at(int addr, int size) {
    if (!valid_aligned(addr, size) || leaf_n_ == 0) return -1;
    int l = addr / min_block_size_;
    int b = size / min_block_size_;
    if (!is_all_free(l, b)) return -1;
    range_assign(1, 0, leaf_n_, height_, l, l + b, 0);
    return addr;
  }

  void free_at(int addr, int size) {
    if (!valid_aligned(addr, size) || leaf_n_ == 0) return;
    int l = addr / min_block_size_;
    int b = size / min_block_size_;
    range_assign(1, 0, leaf_n_, height_, l, l + b, 1);
  }

private:
  int ram_size_{};
  int min_block_size_{};
  int leaf_n_{};   // number of min-block units
  int height_{};   // log2(leaf_n_)

  unsigned int *mask_{nullptr}; // per node: bit t set => exists a free block of size 2^t leaves in subtree
  int *lazy_{nullptr};          // -1 none, 0 set occupied, 1 set free
  int *depth_{nullptr};         // depth (k) where node interval length = 2^k leaves

  // Helpers
  static int log2i(int x) {
    int k = 0;
    while ((1 << k) < x) ++k;
    return k;
  }

  bool valid_size(int size) const {
    if (size <= 0 || size > ram_size_) return false;
    if (size % min_block_size_ != 0) return false;
    int b = size / min_block_size_;
    // b must be power of two
    if ((b & (b - 1)) != 0) return false;
    return true;
  }

  bool valid_aligned(int addr, int size) const {
    if (!valid_size(size)) return false;
    if (addr < 0 || addr + size > ram_size_) return false;
    if (addr % size != 0) return false;
    return true;
  }

  // Build segment tree with all-free initial state
  void build(int p, int l, int r, int dep) {
    lazy_[p] = -1;
    depth_[p] = dep;
    // if entirely free, mask has all bits 0..dep set
    mask_[p] = (dep >= 31) ? 0xFFFFFFFFu : ((1u << (dep + 1)) - 1u);
    if (dep == 0) return;
    int mid = (l + r) >> 1;
    build(p << 1, l, mid, dep - 1);
    build(p << 1 | 1, mid, r, dep - 1);
  }

  inline unsigned int full_mask(int dep) const {
    return (dep >= 31) ? 0xFFFFFFFFu : ((1u << (dep + 1)) - 1u);
  }

  inline void apply_set(int p, int val) {
    // val 1 => free, 0 => occupied
    lazy_[p] = val;
    if (val == 1) mask_[p] = full_mask(depth_[p]);
    else mask_[p] = 0u;
  }

  inline void push_down(int p) {
    if (lazy_[p] == -1) return;
    int lc = p << 1, rc = p << 1 | 1;
    apply_set(lc, lazy_[p]);
    apply_set(rc, lazy_[p]);
    lazy_[p] = -1;
  }

  inline void pull_up(int p) {
    int dep = depth_[p];
    if (dep == 0) return; // leaf; mask already set
    unsigned int ml = mask_[p << 1];
    unsigned int mr = mask_[p << 1 | 1];
    // bits 0..dep-1: OR of children
    unsigned int sub = ml | mr;
    // bit dep: both children fully free at depth dep-1
    unsigned int both = ((ml >> (dep - 1)) & 1u) & ((mr >> (dep - 1)) & 1u);
    mask_[p] = sub | (both << dep);
  }

  // Range assign [ql, qr) to val (0 occupied, 1 free)
  void range_assign(int p, int nl, int nr, int dep, int ql, int qr, int val) {
    if (ql <= nl && nr <= qr) {
      apply_set(p, val);
      return;
    }
    push_down(p);
    int mid = (nl + nr) >> 1;
    if (ql < mid) range_assign(p << 1, nl, mid, dep - 1, ql, qr, val);
    if (qr > mid) range_assign(p << 1 | 1, mid, nr, dep - 1, ql, qr, val);
    pull_up(p);
  }

  bool is_all_free(int l, int len) {
    // Range [l, l+len) is aligned and size is power of two
    return is_all_free_rec(1, 0, leaf_n_, height_, l, l + len);
  }

  bool is_all_free_rec(int p, int nl, int nr, int dep, int ql, int qr) {
    if (ql <= nl && nr <= qr) {
      int need = log2i(qr - ql);
      // In this exact cover, dep should equal need; but to be robust, check bit
      return ((mask_[p] >> need) & 1u) != 0u;
    }
    push_down(p);
    int mid = (nl + nr) >> 1;
    if (qr <= mid) return is_all_free_rec(p << 1, nl, mid, dep - 1, ql, qr);
    if (ql >= mid) return is_all_free_rec(p << 1 | 1, mid, nr, dep - 1, ql, qr);
    // Should not happen for aligned ranges, but if it does, both must be fully free
    bool left = is_all_free_rec(p << 1, nl, mid, dep - 1, ql, mid);
    if (!left) return false;
    bool right = is_all_free_rec(p << 1 | 1, mid, nr, dep - 1, mid, qr);
    return left && right;
  }

  bool has_free_block(int d) const {
    if (leaf_n_ == 0) return false;
    return ((mask_[1] >> d) & 1u) != 0u;
  }

  int find_first_block(int p, int nl, int nr, int dep, int target_d) {
    // Precondition: there exists at least one free block of size 2^target_d in this subtree
    if (((mask_[p] >> target_d) & 1u) == 0u) return -1;
    if (dep == target_d) {
      return nl; // this whole interval is free
    }
    push_down(p);
    int mid = (nl + nr) >> 1;
    // Check left child first
    if (((mask_[p << 1] >> target_d) & 1u) != 0u) {
      return find_first_block(p << 1, nl, mid, dep - 1, target_d);
    }
    // Else must be in right child
    return find_first_block(p << 1 | 1, mid, nr, dep - 1, target_d);
  }
};

} // namespace sjtu

