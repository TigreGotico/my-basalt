// include/basalt/spec/draft_ring.hpp - which positions a block drafter's context rings hold: rows are committed as the
// model reads them, position p in cell p % cells.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::spec {

struct DraftRing {
    int64_t cells = 0;
    int64_t from = 0;   ///< the lowest position the rings hold for this conversation
    int64_t end = 0;    ///< the position after the last committed row

    void reset(int64_t pos) { from = end = pos; }
    /// Rows were written up to `to`, a draft block's own or rejected ones included. A row at p takes the cell of
    /// p - cells, so what they wrapped over is gone, after a rewind too.
    void written(int64_t to) { from = std::max(from, to - cells); }
    void commit(int64_t pos, int n) {
        if (pos == 0 || pos > end || pos < from) from = pos;
        written(pos + n);
        end = pos + n;
    }
    /// The conversation goes back to pos in place: the rows below it stay, unless none is left there.
    void rewind(int64_t pos) {
        if (pos > end) {
            reset(pos);
            return;
        }
        end = std::min(end, pos);
        from = std::min(from, end);
    }
    /// Whether a block can reach rows pos .. pos + n - 1 of a read that goes on to `stop` before anything drafts: rows a
    /// ring's cells or more below the stop are out of every block's reach, and the rows read after them take their cells.
    bool reaches(int64_t pos, int n, int64_t stop) const { return pos + n + cells > stop; }
    /// What the rings hold once rows pos .. pos + n - 1 have passed uncommitted: nothing below the row after them.
    void skip(int64_t pos, int n) { from = end = pos + n; }
};

}  // namespace basalt::spec
