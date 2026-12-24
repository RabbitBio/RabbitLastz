//-------+---------+---------+---------+---------+---------+---------+--------=
//
// File: gapped_extend.c
//
//----------
//
// gapped_extend--
//	Support for extending anchors to alignments (gaps allowed).
//
// The Y-drop variant of dynamic programming is applied to create a gapped
// alignment by extending in both directions from each 'anchor point".  We use
// the term Y-drop to distinguish this from the similar X-drop technique for
// ungapped alignments.
//
// The underlying DP algorithm here is the one shown in figure 4 of reference
// [1].  However, where the algorithm in [1] computes the entire DP matrix, we
// only compute horizontal slices of the DP matrix, with the bounds of each row
// determined by (1) any neighboring alignment segments, and (2) cells scoring
// less than Y from the max score.
//
// Throughout this module, we consider sequence 1 ("target") on the vertical
// edge of the dynamic programming matrix, and sequence 2 ("query") horizontal.
// Deletions are vertical, insertions horizontal.
//
// More detailed information can be found in the headers of the functions.
// Specifically, the function ydrop_one_sided_align() is the heart of the DP
// algorithm, and contains more details.
//
// References:
//	[1] Approximate Matching of Regular Expressions.  Myers and Miller, Bull.
//	    Math. Biol. 51 (1989), pp. 5-37.
//
//----------

//----------
//
// ~~~ github issue 52 ~~~ 
//
// Some of the code here has potential overflow issues if tb->size > INT_MAX.
// This is because it, and some derived variables, are incorrectly treated as
// if they were ints. As this writing (Oct/2022) it is more prudent to limit
// tb->size to INT_MAX (that limit is enforced in lastz.c) than to risk
// breaking the core gapped alignment code here.
//
//----------

//----------
//
// other files
//
//----------

#include <stdlib.h>				// standard C stuff
#define  true  1
#define  false 0
#include <string.h>				// standard C string stuff
#include <limits.h>				// standard C value limit stuff
#include <stdint.h>
#include <stdatomic.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include "build_options.h"		// build options
#include "utilities.h"			// utility stuff
#include "dna_utilities.h"		// dna/scoring stuff
#include "sequences.h"			// sequence stuff
#include "segment.h"			// segment table management stuff
#include "edit_script.h"		// alignment edit script stuff
#include "diag_hash.h"			// diagonals hashing stuff
#include "identity_dist.h"		// identity distribution stuff
#include "coverage_dist.h"		// query coverage distribution stuff
#include "continuity_dist.h"	// query continuity distribution stuff
#include "output.h"				// alignment outout format stuff

#define  gapped_extend_owner	// (make this the owner of its globals)
#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_SVE2)
#include <arm_sve.h>
#endif
#include "gapped_extend.h"		// interface to this module

// debugging defines

//#define snoopAnchors			// if this is defined, extra code is added to
								// .. track anchors through the alignment
								// .. process
//#define snoopAnchorToGapped	// if this is defined, extra code is added to
								// .. track anchors through the alignment
								// .. process (different than snoopAnchors)
//#define snoopBlocks			// if this is defined, extra code is added to
								// .. track alignment blocks through the process
//#define snoopSubprobs			// if this is defined, extra code is added to
								// .. report alignment sub-problems
//#define snoopAlgorithm		// if this is defined, extra code is added to
								// .. track the dynamic programming algorithm
//#define snoopAlgorithmTrap	// if this is defined, extra code is added to
								// .. allow trapping the dynamic programming
								// .. algorithm in a debugger, at a specific
								// .. cell

//#define debugPosA1 15384592	// if defined (and snoopAlgorithm is also),
//#define debugPosA2 11569819	// .. only information about extension of this
//#define debugPosB1 130		// .. particular seed is output;  note that
//#define debugPosB2 136		// .. this position is origin-zero

//#define snoopTraceback		// if this is defined, extra code is added to
								// .. track the dynamic programming algorithm's
								// .. traceback process

//#define debugHspImmediate		// if this is defined, extra code is added to
								// .. aid debugging of gappily_extend_hsps()

//#define snoopBatches			// if this is defined, extra code is added to
								// .. track the processing of HSPs in batches
//#define snoopEditScripts		// if this is defined, extra code is added to
								// .. examine the edit scripts created by
								// .. format_alignment()
//#define snoopAlignioInput		// if this is defined, extra code is added to
								// .. examine the alignio data structure, which
								// .. is used to pass data into ydrop_align()
//#define snoopAlignioOutput	// if this is defined, extra code is added to
								// .. examine the results in the alignio data
								// .. structure, which is used to pass data out
								// .. of ydrop_align()

//#define snoopSpecialHsp		// if this is defined, extra code is added to
//								// .. so that only one particular HSP is
//								// .. processed
//#define specialPosA 439		// if defined (and snoopSpecialHsp is also),
//#define specialPosB 16		// .. only this HSP is processed;  note that
//								// .. this position is origin-zero

//#define snoopBounds			// if this is defined, extra code is added to
								// .. examine bounding alignments

//----------
//
// stats to augment crude profiling
//
//----------

//--- this module's contribution to profiling for the whole program --

#ifndef dbgTiming
#define dbg_timing_set_stat(field,val)     ;
#define dbg_timing_count_stat(field)       ;
#define dbg_timing_report_stat(field,name) ;
#endif // not dbgTiming

#ifdef dbgTiming
struct
	{
	int numExtensions;
	} gappedExtendTimingStats;

#define dbg_timing_set_stat(field,val)     (gappedExtendTimingStats.field = val)
#define dbg_timing_count_stat(field)       ++gappedExtendTimingStats.field
#define dbg_timing_report_stat(field,name) fprintf(stderr,"%-26s %d\n",name":",gappedExtendTimingStats.field)
#endif // dbgTiming

//--- profiling for this module only --

#ifndef dbgTimingGappedExtend
#define dbg_timing_gapped_extend_sub(v) ;
#define dbg_timing_gapped_extend_add(v) ;
#define dbg_timing_gapped_extend_copy(dst,src) ;
#define dbg_timing_gapped_extend_report(f,v,s) ;
#endif // not dbgTimingGappedExtend

#ifdef dbgTimingGappedExtend
#define read_clock() microsec_clock()
#define clocksPerSec 1000000
u64 microsec_clock (void);  // (from lastz.c)

s64 debugClockAboveBelow         = 0,
    debugClockLeftRight          = 0,
    debugClockYdropAlign         = 0,
    debugClockYdropOneSidedAlign = 0,
    debugClockUpdateLrBounds     = 0,
    debugClockNextSweepSeg       = 0,
    debugClockPrevSweepSeg       = 0,
    debugClockUpdateActiveSegs   = 0,
    debugClockFilterActiveSegs   = 0;

#define dbg_timing_gapped_extend_sub(v)  { v -= (s64) read_clock();  }
#define dbg_timing_gapped_extend_add(v)  { v += (s64) read_clock();  }
#define dbg_timing_gapped_extend_copy(dst,src) { dst = src; }

#define dbg_timing_gapped_extend_report(f,v,s) { fprintf(f,"%-26s %.3f\n",s":",((float)(v))/clocksPerSec); }
#endif // dbgTimingGappedExtend

//----------
//
// private data
//
//----------

// miscellany

#define negInf negInfinity

#define anchorPeakLen 31

#undef  min
#define min(x,y) ((x)<(y)?(x):(y))
#undef  max
#define max(x,y) ((x)>(y)?(x):(y))

#define signed_difference(a,b) (((sgnpos)(a))-((sgnpos)(b)))

// straight alignment segments

typedef struct aliseg
	{
	char		type;			// one of diagSeg, horzSeg, vertSeg
	unspos		b1, b2, e1, e2;
	struct aliseg* nextSeg;
	struct aliseg* prevSeg;
	} aliseg;

#define diagSeg 0
#define horzSeg 1				// parallel to sequence 2
#define vertSeg 2				// parallel to sequence 1

// gapped alignment;  this starts as a single point anchor, and is then extended
// into an alignment

typedef struct galign
	{
	unspos		pos1, pos2;		// anchor location or start of alignment (these
								// .. are origin-zero)
	unspos		end1, end2;		// end of alignment (these are inclusive)
	u64			hspId;			// (for debugging) uniquely identifies the
								// .. hsp that led to this alignment attempt

	aliseg*		firstSeg;		// the alignment, in diagonal, vertical and
	aliseg*		lastSeg;		// .. horizontal segments

	alignel*	align;			// second form of the alignment, for external
								// .. consumption only

	struct galign *leftAlign1;	// at the alignment's beginning and ending
	struct galign *rightAlign1;	// .. points, we keep pointers to the alignments
	struct galign *leftAlign2;	// .. immediately left and right of the terminus
	struct galign *rightAlign2;

	aliseg*		leftSeg1;		// these correspond to leftAlign1, etc., and
	aliseg*		rightSeg1;		// .. are the closest segments to the alignment
	aliseg*		leftSeg2;		// .. (e.g. leftSeg1 is a segment in leftAlign1)
	aliseg*		rightSeg2;

	struct galign* next;		// alignments are linked both by increasing
	struct galign* prev;		// .. start-point and by decreasing end-point
	struct galign* obiPrev;		// predecessor in orderBegInc (doubly-linked)
	struct galign* oedPrev;		// predecessor in orderEndDec (doubly-linked)
	aliseg*		segArr;			// contiguous segment array in thread-local SegArena
	u32			nSegs;			// number of segments in segArr
	u32			insId;			// monotonic insertion id for exact obi tie-breaking
	u32			visitTag;		// deduplication tag for spatial interval queries
	} galign;

// input/output for ydrop_align()

typedef struct alignio
	{
	// the following must be supplied by caller

	u8*		seq1, *seq2;		// target and query sequences
	u8*		rev1, *rev2;		// reverse of target and query sequences (NOT
								// .. reverse complement)
	unspos	len1, len2;			// total length of sequences
	unspos	low1, low2;			// limits of sub-interval in each sequence;  low
	unspos	high1, high2;		// .. is the leftmost position allowed;  high is
								// .. one past the rightmost position  allowed;
								// .. both are origin-0 indexes into seq->v[]
	unspos	anchor1, anchor2;	// position to start the alignment
	u64		hspId;				// (for debugging) uniquely identifies the
								// .. hsp that led to this alignment attempt

	scoreset* scoring;			// substitution and gap scores to use
	score	yDrop;				// value of Y-dropoff parameter
	int		trimToPeak;			// whether y-drop should be trimmed (see
								// description in ydrop_one_sided_align)
	tback*	tb;					// block of memory for alignment trace-back

	galign* leftAlign;			// closest alignment to left of anchor pt
	galign* rightAlign;			// closest alignment to right of anchor pt
	aliseg* leftSeg;			// specific segment of leftAlign
	aliseg* rightSeg;			// specific segment of rightAlign

	galign* aboveList;			// alignments starting above the anchor point
	galign* belowList;			// alignments ending below the anchor point

	// the following are returned by ydrop_align()

	score	s;					// alignment's score
	unspos	start1, start2;		// alignment's start on target and query
	unspos	stop1,  stop2;		// alignment's end on target and query
	editscript* script;			// alignment's edit script
	} alignio;

// dynamic programming structure
//
// We (try to) declare the basic cell with a power-of-two size;  doing so MAY
// improve speed on some platforms, presumably because random indexing into the
// array of dpCells would involve a shift rather than a multiply;  however, if
// we can't figure out what size the padding should be (or if we don't need any,
// as would be the case for dpCell_padding_sz==16), we don't add any

#define unpadded_dpCell_sz (score_sz+score_sz+unspos_sz)

#if (unpadded_dpCell_sz == 12)
#define dpCell_padding_sz 4
#elif (unpadded_dpCell_sz == 20)
#define dpCell_padding_sz 12
#elif (unpadded_dpCell_sz == 24)
#define dpCell_padding_sz 8
#endif


typedef struct dpCell
	{
	score	DD, CC;
	unspos	mask;		// mask out grid points that are part of previous
						// .. alignments
#ifdef dpCell_padding_sz
	char	padding[dpCell_padding_sz];
#endif
	} dpCell;

typedef struct dpMatrix
	{
	dpCell*	p;
	u32		len;
	} dpMatrix;

// linked list of active segments

typedef struct activeseg
	{
	aliseg*	seg;
	unspos	x;			// column position where segment intersects sweep row;
						// .. this is relative to the current slice of the DP
						// .. matrix, e.g. ranging from LY to RY in the context
						// .. of the alignment sweep
	unspos	lastRow;	// (also relative to the alignment sweep)
	char	type;		// one of diagSeg, horzSeg, vertSeg
	char	filter;
	struct activeseg* next;
	} activeseg;


#ifdef snoopSubprobs
seq* snoopSubprobsSeq1;
seq* snoopSubprobsSeq2;
#endif // snoopSubprobs


// segment batches-- partitioning of a segment table

typedef struct segbatch
	{
	u32		start;				// index (into a segment table) of the first
								// .. entry in a batch
	u32		end;				// index (into a segment table) of the first
								// .. entry NOT in a batch (i.e. the one after
								// .. the last entry).
	partition*	part;			// sequence partition that "contains" this
								// .. batch;  this can be NULL if we aren't
								// .. dealing with partitions
	} segbatch;

typedef struct sbtable
	{
	u32		size;				// the number of entries allocated for batch[]
	u32		len;				// the number of batches (the number of entries
								// .. actually used)
	segbatch batch[1];			// the batch table (variable-length array)
	} sbtable;

#define sbtable_bytes(size) (sizeof(sbtable) + (((size)-1)*sizeof(segbatch)))

// flag related to reprting of "truncated alignments"

static _Thread_local int     haveReportedTruncation = false;
static _Thread_local unspos  tls_env_max_row        = 0;
static _Thread_local unspos  tls_env_max_ry         = 0;
static _Thread_local int64_t tls_env_min_reld       = 0;
static _Thread_local int64_t tls_env_max_reld       = 0;
static _Thread_local int         tls_spec_mode          = 0;
static _Thread_local int         tls_spec_truncated     = 0;
static _Thread_local tback*      tls_spec_tb            = NULL;
static _Thread_local u32         tls_spec_tb_bytes      = 0;
static _Thread_local editscript* tls_es_right           = NULL;
static _Thread_local editscript* tls_spec_es_left       = NULL;
static _Thread_local editscript* tls_spec_es_right      = NULL;

static inline editscript* reset_tls_edit_script(editscript** slot)
	{
	editscript* s = *slot;
	if (__builtin_expect(s == NULL, 0))
		{
		u32 entries = 256u;
		s = (editscript*) zalloc_or_die ("reset_tls_edit_script", edit_script_bytes(entries));
		s->size = entries;
		*slot = s;
		}
	s->len    = 0;
	s->tailOp = 0;
	return s;
	}

//=== Thread-local Contiguous aliseg Arena & O(1) Spatial Row-Bucket Index ===

#define SEG_SLAB_CAP  65536u
#define SP_BIN_SHIFT  13u     // 8192 bp per vertical row bin

typedef struct SegSlab {
	struct SegSlab* next;
	u32             used;
	u32             cap;
	aliseg          segs[1];
} SegSlab;

typedef struct {
	SegSlab* head;
	SegSlab* cur;
	int      active;
} SegArena;

typedef struct {
	galign* m;
	u32     next;
} SpOvNode;

typedef struct {
	int      active;
	u32      n_bins;
	u32      cap_bins;
	u32      bm_words;
	u32      cap_bm;
	galign** obi_first;
	galign** oed_first;
	u64*     obi_bm;
	u64*     oed_bm;
	u32*     ov_head;
	SpOvNode* ov_nodes;
	u32      ov_used;
	u32      ov_cap;
	galign*  obi_tail;
	galign*  oed_tail;
	u32      ins_seq;
	u32      visit_clock;
} SpatialAlignIdx;

static _Thread_local SegArena        tls_seg_arena = { NULL, NULL, 0 };
static _Thread_local SpatialAlignIdx tls_sp_idx    = { 0 };

static void seg_arena_reset(SegArena* a) {
	for (SegSlab* s = a->head; s != NULL; s = s->next) s->used = 0;
	a->cur = a->head;
}

static void seg_arena_free_all(SegArena* a) {
	SegSlab* s = a->head;
	while (s) {
		SegSlab* nx = s->next;
		free(s);
		s = nx;
	}
	a->head = a->cur = NULL;
	a->active = 0;
}

static aliseg* seg_arena_reserve(SegArena* a, u32 max_segs) {
	u32 want = max_segs < 4u ? 4u : max_segs;
	SegSlab* s = a->cur;
	while (s != NULL && s->used + want > s->cap) {
		s = s->next;
	}
	if (s == NULL) {
		u32 cap = want > SEG_SLAB_CAP ? (want + 4096u) : SEG_SLAB_CAP;
		SegSlab* ns = (SegSlab*)malloc_or_die("seg_arena_reserve", sizeof(SegSlab) + (size_t)(cap - 1u) * sizeof(aliseg));
		ns->next = NULL;
		ns->used = 0;
		ns->cap  = cap;
		if (a->head == NULL) {
			a->head = ns;
		} else {
			SegSlab* t = a->head;
			while (t->next != NULL) t = t->next;
			t->next = ns;
		}
		s = ns;
	}
	a->cur = s;
	return &s->segs[s->used];
}

static inline aliseg* seg_arena_push(SegArena* a) {
	SegSlab* s = a->cur;
	if (__builtin_expect(s == NULL || s->used >= s->cap, 0)) {
		seg_arena_reserve(a, 16u);
		s = a->cur;
	}
	return &s->segs[s->used++];
}

static void sp_idx_init(SpatialAlignIdx* sp, unspos seq1_len, u32 n_anchors) {
	if (seq1_len < 16384u || n_anchors < 32u) {
		sp->active = 0;
		return;
	}
	u32 nb = (u32)(seq1_len >> SP_BIN_SHIFT) + 2u;
	u32 bw = (nb + 63u) >> 6;
	if (nb > sp->cap_bins) {
		u32 nc = nb + (nb >> 2) + 256u;
		free(sp->obi_first); free(sp->oed_first); free(sp->ov_head);
		sp->obi_first = (galign**)malloc_or_die("sp_obi_first", (size_t)nc * sizeof(galign*));
		sp->oed_first = (galign**)malloc_or_die("sp_oed_first", (size_t)nc * sizeof(galign*));
		sp->ov_head   = (u32*)    malloc_or_die("sp_ov_head",   (size_t)nc * sizeof(u32));
		sp->cap_bins  = nc;
	}
	if (bw > sp->cap_bm) {
		u32 nc = bw + 64u;
		free(sp->obi_bm); free(sp->oed_bm);
		sp->obi_bm = (u64*)malloc_or_die("sp_obi_bm", (size_t)nc * sizeof(u64));
		sp->oed_bm = (u64*)malloc_or_die("sp_oed_bm", (size_t)nc * sizeof(u64));
		sp->cap_bm = nc;
	}
	if (sp->ov_cap == 0) {
		sp->ov_cap   = 4096u;
		sp->ov_nodes = (SpOvNode*)malloc_or_die("sp_ov_nodes", (size_t)sp->ov_cap * sizeof(SpOvNode));
	}
	memset(sp->obi_first, 0,    (size_t)nb * sizeof(galign*));
	memset(sp->oed_first, 0,    (size_t)nb * sizeof(galign*));
	memset(sp->obi_bm,    0,    (size_t)bw * sizeof(u64));
	memset(sp->oed_bm,    0,    (size_t)bw * sizeof(u64));
	memset(sp->ov_head,   0xFF, (size_t)nb * sizeof(u32));
	sp->n_bins      = nb;
	sp->bm_words    = bw;
	sp->ov_used     = 0;
	sp->obi_tail    = NULL;
	sp->oed_tail    = NULL;
	sp->ins_seq     = 0;
	sp->visit_clock = 0;
	sp->active      = 1;
}

static void sp_idx_clear_batch(SpatialAlignIdx* sp) {
	if (!sp->active) return;
	memset(sp->obi_first, 0,    (size_t)sp->n_bins * sizeof(galign*));
	memset(sp->oed_first, 0,    (size_t)sp->n_bins * sizeof(galign*));
	memset(sp->obi_bm,    0,    (size_t)sp->bm_words * sizeof(u64));
	memset(sp->oed_bm,    0,    (size_t)sp->bm_words * sizeof(u64));
	memset(sp->ov_head,   0xFF, (size_t)sp->n_bins * sizeof(u32));
	sp->ov_used  = 0;
	sp->obi_tail = NULL;
	sp->oed_tail = NULL;
	sp->ins_seq  = 0;
}

static void sp_idx_free_all(SpatialAlignIdx* sp) {
	free(sp->obi_first); free(sp->oed_first);
	free(sp->obi_bm);    free(sp->oed_bm);
	free(sp->ov_head);   free(sp->ov_nodes);
	memset(sp, 0, sizeof(*sp));
}

static inline int sp_next_set_bit(const u64* bm, u32 bm_words, u32 start_bit) {
	u32 w = start_bit >> 6;
	if (w >= bm_words) return -1;
	u64 m = bm[w] & (~0ULL << (start_bit & 63u));
	while (m == 0ULL) {
		if (++w >= bm_words) return -1;
		m = bm[w];
	}
	return (int)((w << 6) + (u32)__builtin_ctzll(m));
}

static inline int sp_prev_set_bit(const u64* bm, u32 start_bit) {
	u32 w = start_bit >> 6;
	u32 rem = start_bit & 63u;
	u64 m = bm[w] & ((rem == 63u) ? ~0ULL : ((1ULL << (rem + 1u)) - 1ULL));
	while (m == 0ULL) {
		if (w == 0u) return -1;
		m = bm[--w];
	}
	return (int)((w << 6) + (63u - (u32)__builtin_clzll(m)));
}

static inline int precedes_in_obi(const galign* a, const galign* b) {
	return (a->pos1 < b->pos1) || (a->pos1 == b->pos1 && a->insId > b->insId);
}

// O(log K) contiguous segment lookup: guaranteed never to land on horzSeg because horzSeg.e1 == prev_diagSeg.e1!
static inline aliseg* find_first_seg_ge(const galign* obi, unspos target_y) {
	if (__builtin_expect(obi->segArr != NULL, 1)) {
		aliseg* arr = obi->segArr;
		u32 n = obi->nSegs;
		if (n == 0u || arr[n - 1u].e1 < target_y) return NULL;
		if (n <= 8u) {
			for (u32 i = 0; i < n; i++) {
				if (arr[i].e1 >= target_y) return &arr[i];
			}
			return NULL;
		}
		u32 lo = 0u, hi = n - 1u;
		while (lo < hi) {
			u32 mid = (lo + hi) >> 1;
			if (arr[mid].e1 < target_y) lo = mid + 1u;
			else                        hi = mid;
		}
		return &arr[lo];
	}
	for (aliseg* bp = obi->firstSeg; bp != NULL; bp = bp->nextSeg) {
		if (bp->e1 >= target_y) return bp;
	}
	return NULL;
}

//----------
//
// prototypes for private functions
//
//----------

static unspos   segment_peak       (u8* s1, u8* s2, unspos segLength,
                                    scoreset* scoring);
static sbtable* batched_segments   (segtable* anchors, seqpartition* sp);
static galign** init_from_anchors  (segtable* anchors, u32 numExtraSlots);
static int      identical_sequences (seq* seq1, seq* seq2,
                                    scoreset* scoring, score* s);
static int      identical_partitioned_sequences
                                   (seq* seq1, seq* seq2);
static int      identical_partition_of_sequence
                                   (seq* seq1, seq* seq2);
static score    score_identical_partition
                                   (seq* seq1, seq* seq2,
                                    partition* p1, partition* p2,
                                    scoreset* scoring);
static score    score_identical_partition_of
                                   (seq* seq1, seq* seq2,
                                    partition* p1,
                                    scoreset* scoring);
static void     ydrop_align        (alignio* io);
static score    ydrop_one_sided_align (alignio* io, int reversed,
                                    u8* A, u8* B, unspos M, unspos N,
                                    int trimToPeak,
                                    editscript** script,
                                    unspos* end1, unspos* end2);
static void     dp_ready           (dpMatrix* dynProg, unspos needed);
static int      msp_left_right     (galign* obi, galign* m);
static void     get_above_below    (alignio* io, galign* obi, galign* oed);
static void     align_left_right   (galign* obi, galign* m);
static void     insert_align       (galign* m, galign** obi, galign** oed);
static void     update_LR_bounds   (int reversed,
                                    aliseg** rightSeg,   aliseg** leftSeg,
                                    galign** rightAlign, galign** leftAlign,
                                    unspos row, unspos anchor1, unspos anchor2,
                                    sgnpos* L, sgnpos* R,
                                    unspos* LY, unspos* RY);
static sgnpos   next_sweep_seg     (int lookRight, aliseg** bp, galign** mp,
                                    unspos row, unspos anchor1, unspos anchor2);
static sgnpos   prev_sweep_seg     (int lookRight, aliseg** bp, galign** mp,
                                    unspos row, unspos anchor1, unspos anchor2);
static void     update_active_segs (int reversed, activeseg** active,
                                    galign** alignList, u32* dpMask, u32 maskTag,
                                    unspos row, unspos anchor1, unspos anchor2,
                                    unspos LY, unspos RY);
static void     build_active_seg   (int reversed, activeseg* act, u32* dpMask, u32 maskTag,
                                    unspos row, unspos anchor1, unspos anchor2,
                                    unspos LY, unspos RY);
static activeseg* add_new_active   (int reversed, activeseg* active,
                                    galign* alignList, u32* dpMask, u32 maskTag,
                                    unspos row, unspos anchor1, unspos anchor2,
                                    unspos LY, unspos RY);
static void     filter_active_segs (activeseg** active, int filter);
static alignel* format_alignment   (alignio* io, galign* m);
static void     save_seg           (galign* m,
                                    unspos b1, unspos b2, unspos e1, unspos e2);

#ifdef snoopAlignioInput
static void     dump_alignio_input (FILE* f, alignio* io);
#endif // snoopAlignioInput
#if ((defined(snoopAlignioOutput)) || (defined(snoopEditScripts)))
static void     dump_alignio_output(FILE* f, alignio* io);
#endif // snoopAlignioOutput OR snoopEditScripts

static u64      count_paired_bases (galign* mp);
static void     warn_for_paired_bases_limit (seq* seq2, u64 maxPairedBases,
                                    int overlyPairedKeep);

//----------
//
// reduce_to_points--
//	Convert each segment in a table to it's "peak".  The definition of peak is
//	the midpoint of the highest scoring subsegment of a given length.
//
//----------
//
// Arguments:
//	seq*		seq1:		The first sequence.
//	seq*		seq2:		The second sequence.
//	scoreset*	scoring:	The scoring scheme to use.
//	segtable*	anchors:	The segment table to modify.
//
// Returns:
//	(nothing)
//
//----------

void reduce_to_points
   (seq*		seq1,
	seq*		seq2,
	scoreset*	scoring,
	segtable*	anchors)
	{
	u32			ix;
	segment*	seg;
	unspos		peak;
	int			reportAnchor = false;

	if (gapped_extend_dbgShowAnchors)
		{
		if (anchors->len == 0)
			fprintf (stderr, "reduce_to_points: no anchors\n");
		else
			fprintf (stderr, "reduce_to_points: %s anchors\n",
			                 ucommatize(anchors->len));
		}

	for (ix=0,seg=anchors->seg ; ix<anchors->len ; ix++,seg++)
		{
		if (gapped_extend_dbgShowAnchors)
			{
			reportAnchor = ((gapped_extend_dbgShowAnchorsHowOften == 0)
		                 || (ix % gapped_extend_dbgShowAnchorsHowOften == 0));
			if (reportAnchor)
				fprintf (stderr, "reduce_to_points: reducing [%s] ("
				                 unsposSlashFmt " " unsposFmt
				                 " diag=" sgnposFmt
				                 " score=" scoreFmtSimple ")",
				                 commatize(ix),
				                 seg->pos1, seg->pos2, seg->length,
				                 diagNumber(seg->pos1,seg->pos2),
				                 seg->s);
			}

		peak = segment_peak (seq1->v+seg->pos1, seq2->v+seg->pos2, seg->length,
		                     scoring);
		seg->pos1   += peak;
		seg->pos2   += peak;
		seg->length =  0;

		if (reportAnchor)
			fprintf (stderr, " to (" unsposSlashFmt " " unsposFmt ")\n",
			                 seg->pos1, seg->pos2, seg->length);
		}

	gapped_extend_add_stat (numAnchors, anchors->len);
	}


static unspos segment_peak
   (u8*			s1,
	u8*			s2,
	unspos		segLength,
	scoreset*	scoring)
	{
	u8*			t1 = s1;
	u8*			t2 = s2;
	score		similarity, best;
	unspos		ix, peak;

	if (segLength <= anchorPeakLen)
		peak = segLength / 2;
	else
		{
		similarity = 0;
		for (ix=0 ; ix<anchorPeakLen; ix++)
			{
			similarity += scoring->sub[*t1++][*t2++];
			//printf ("[%d] %c %c " scoreFmtSimple " " scoreFmtSimple "\n",
			//        ix, t1[-1], t2[-1], scoring->sub[t1[-1]][t2[-1]], similarity);
			}
		best = similarity;
		peak = anchorPeakLen / 2;

		for ( ; ix<segLength; ix++)
			{
			similarity -= scoring->sub[*s1++][*s2++];
			similarity += scoring->sub[*t1++][*t2++];
			//printf ("[%d] %c %c " scoreFmtSimple " " scoreFmtSimple "\n",
			//        ix, t1[-1], t2[-1], scoring->sub[t1[-1]][t2[-1]], similarity);
			if (similarity > best)
				{
				best = similarity;
				peak = ix - (anchorPeakLen / 2);
				}
			}

		gapped_extend_count_stat (numPeaks);
		gapped_extend_add_stat   (totalPeakScore, best);
		// printf ("peak: " unsposFmt " " scoreFmtSimple "\n", peak, best);
		}

	return peak;
	}

//----------
//
// gapped_extend--
//	performed gapped extension given a set of anchor segments.
//
//----------
//
// Arguments:
//	seq*		seq1:			The sequence being searched.
//	u8*			rev1:			The reverse (NOT reverse complement) of seq1,
//								.. as a zero-terminated string.
//	seq*		seq2:			The sequence being searched for.
//	u8*			rev2:			The reverse of the seq2 (analagous to rev1).
//	int			inhibitTrivial: true => don't output the trivial self-alignment.
//	scoreset*	scoring:		The scoring scheme to use.
//	segtable*	anchors:		The anchor segments.
//	void*		tb:				Memory in which to track gapped alignment
//								.. traceback.
//	int			allBounds:		true  => bound gapped alignments by *all* gapped
//								         .. extensions of higher-scoring HSPs (a
//								         .. la blastz)
//								false => bound gapped alignments only by gapped
//								         .. extensions that meet the score
//								         .. threshold
//	score		yDrop:			Threshold to stop gapped extensions;  if the
//								.. score drops off by more than yDrop, extension
//								.. stops
//	int			trimToPeak:		Whether y-drop should be trimmed (see
//								.. description in ydrop_one_sided_align).
//	sthresh		scoreThresh:	Minimum score required;  gapped alignments are
//								.. discarded if they score less than this.
//	u64			maxPairedBases:	Maximum number of "paired bases" we'll allow.
//								.. A paired base is a match or substitution in
//								.. the DP matrix.  If we exceed this limit, we
//								.. abort processing.  However, any gapped
//								.. alignments we find up to that point are part
//								.. of what we return.  A value of zero inidcates
//								.. there is no limit.
//	int			overlyPairedWarn: true => write a warning message when a query
//								..        .. exceeds the maxPairedBases
//								..        .. threshold.
//	int			overlyPairedKeep:
//								How we should treat alignments for queries that
//								.. exceed the maxPairedBases threshold.
//								..   false => we discard all the alignments
//								..   true  => we output whatever alignments we
//								..            .. happened to find prior to
//								..            .. exceeding the limit
//
// Returns:
//	A linked list of alignments.  The caller is responsible for disposing of
//	these.  The caller must also deallocate other memory;  see note (1) below.
//
//----------
//
// Notes:
//
// (1)	This routine calls other routines that allocate long-term memory.  The
//		Calling program is repsonsible for making sure that this memory is
//		disposed of at the appropriate time (usually at program exit).  This
//		should be done by calling free_segment_batches().
//
//----------

//=== stuff for gapped_extend_verbosity ===

#define debugGappedExtendVerbosity_1                                         \
	if (gapped_extend_verbosity >= 2)                                        \
		{                                                                    \
		pos1 = mp->pos1;                                                     \
		pos2 = mp->pos2;                                                     \
		                                                                     \
		if (sp1->p != NULL)                                                  \
			{                                                                \
			part =  lookup_partition (seq1, pos1);                           \
			pos1 += part->sepBefore + 1;                                     \
			}                                                                \
		if (sp2->p != NULL)                                                  \
			{                                                                \
			part =  lookup_partition (seq2, pos2);                           \
			pos2 += part->sepBefore + 1;                                     \
			}                                                                \
		                                                                     \
		pos1 += seq1->startLoc;                                              \
		pos2 += seq2->startLoc;                                              \
		                                                                     \
		fprintf (stderr, "processing anchor #%u (of %u)"                     \
		                 " hspId=" u64Fmt                                    \
		                 " (" unsposSlashFmt ")"                             \
		                 " "  unsposSlashFmt "\n",                           \
						 i+1, anchors->len,                                  \
						 mp->hspId,                                          \
						 mp->pos1, mp->pos2,                                 \
						 pos1,     pos2);                                    \
		}

#define debugGappedExtendVerbosity_2                                         \
	if (gapped_extend_verbosity >= 2)                                        \
		{                                                                    \
		pos1 = mp->pos1;      len1 = mp->end1 - pos1;                        \
		pos2 = mp->pos2;      len2 = mp->end2 - pos2;                        \
		                                                                     \
		if (sp1->p != NULL)                                                  \
			{                                                                \
			part =  lookup_partition (seq1, pos1);                           \
			pos1 += part->sepBefore + 1;                                     \
			}                                                                \
		if (sp2->p != NULL)                                                  \
			{                                                                \
			part =  lookup_partition (seq2, pos2);                           \
			pos2 += part->sepBefore + 1;                                     \
			}                                                                \
		                                                                     \
		pos1 += seq1->startLoc;                                              \
		pos2 += seq2->startLoc;                                              \
		                                                                     \
		fprintf (stderr, "alignment block"                                   \
						 " score=" scoreFmtSimple                            \
						 " at (" unsposSlashFmt ") " unsposSlashFmt          \
						 " length " unsposSlashFmt "\n",                     \
						 mp->align->s,                                       \
						 mp->pos1, mp->pos2, pos1, pos2,                     \
						 len1, len2);                                        \
	}


//=== stuff for gapped_extend_dbgShowIdentity ===
// nota bene: positions reported below are 1-based (not 0-based)

#define debugGappedExtendDbgShowIdentity_1                                   \
	if (gapped_extend_dbgShowIdentity)                                       \
		printf ("discarding " unsposSlashSFmt " score=" scoreFmtSimple "\n", \
				mp->pos1+1, ((seq1->revCompFlags & rcf_rev) != 0)? "-" : "+", \
				mp->pos2+1, ((seq2->revCompFlags & rcf_rev) != 0)? "-" : "+", \
				mp->align->s);

#define debugGappedExtendDbgShowIdentity_2                                   \
	if (gapped_extend_dbgShowIdentity)                                       \
		printf ("discarding " unsposSlashSFmt " score=" scoreFmtSimple "\n", \
				mp->pos1+1, ((seq1->revCompFlags & rcf_rev) != 0)? "-" : "+", \
				mp->pos2+1, ((seq2->revCompFlags & rcf_rev) != 0)? "-" : "+", \
				mp->align->s);

#define debugGappedExtendDbgShowIdentity_3                                   \
	if (gapped_extend_dbgShowIdentity)                                       \
		printf ("keeping " unsposSlashSFmt " score=" scoreFmtSimple "\n",    \
				mp->pos1+1, ((seq1->revCompFlags & rcf_rev) != 0)? "-" : "+", \
				mp->pos2+1, ((seq2->revCompFlags & rcf_rev) != 0)? "-" : "+", \
				mp->align->s);


//=== stuff for snoopAnchors ===

#ifndef snoopAnchors
#define debugSnoopAnchors_1 ;
#endif // not snoopAnchors

#ifdef snoopAnchors

#define debugSnoopAnchors_1                                                  \
	{                                                                        \
	u32 ix;                                                                  \
	fprintf (stderr,"===== msp =====\n");                                    \
	for (ix=0 ; ix<anchors->len ; ix++)                                      \
		{                                                                    \
		fprintf (stderr,"anchors[%3d,hspid=" u64Fmt "] " unsposSlashFmt " " unsposFmt " " scoreFmt, \
		         ix, anchors->seg[ix].hspId,                                 \
		             anchors->seg[ix].pos1+1,                                \
		             anchors->seg[ix].pos2+1,                                \
		             anchors->seg[ix].length,                                \
		             anchors->seg[ix].s);                                    \
		fprintf (stderr,"  msp[%3d] " unsposSlashFmt " " unsposSlashFmt "\n",  \
		         ix, msp[ix]->pos1+1, msp[ix]->pos2+1,                       \
		             msp[ix]->end1,   msp[ix]->end2);                        \
		}                                                                    \
	}

#endif // snoopAnchors


//=== stuff for snoopAnchorToGapped ===

#ifndef snoopAnchorToGapped
#define debugSnoopAnchorToGapped_1 ;
#define debugSnoopAnchorToGapped_2 ;
#define debugSnoopAnchorToGapped_3 ;
#define debugSnoopAnchorToGapped_4 ;
#define debugSnoopAnchorToGapped_5 ;
#endif // not snoopAnchorToGapped

#ifdef snoopAnchorToGapped

#define debugSnoopAnchorToGapped_1                                           \
	fprintf (stderr, "processing anchor #%u (of %u)\n",                      \
					 i+1, anchors->len);

#define debugSnoopAnchorToGapped_2                                           \
	fprintf (stderr, "anchor: " unsposSlashFmt " (diag " sgnposFmt ")\n",    \
	                  mp->pos1, mp->pos2, diagNumber(mp->pos1,mp->pos2));

#define debugSnoopAnchorToGapped_3                                           \
	fprintf (stderr, "  gapped: " unsposSlashFmt " " unsposSlashFmt " " scoreFmt "\n", \
	                 io.start1, io.start2, io.stop1, io.stop2, io.s);

#define debugSnoopAnchorToGapped_4                                           \
	fprintf (stderr, "finished processing %u anchors\n", anchors->len);      \
	fprintf (stderr, "  head=%p\n", head);                                   \
	for (a=head,i=0 ; a!=NULL ; a=a->next,i++)                               \
		fprintf (stderr, "  [%u] %p"                                         \
		                 " %s:" unsposDotsFmt " %s:" unsposDotsFmt "\n",     \
			             i, a,                                               \
			             seq1->header, a->beg1, a->end1,                     \
			             seq2->header, a->beg2, a->end2);

#define debugSnoopAnchorToGapped_5                                           \
	fprintf (stderr, "finished processing %u anchors\n", anchors->len);      \
	fprintf (stderr, "  paired threshold was exceeded\n");

#endif // snoopAnchorToGapped

//=== stuff for snoopBlocks ===

#ifndef snoopBlocks
#define debugSnoopBlocks_1 ;
#define debugSnoopBlocks_2 ;
#define debugSnoopBlocks_3 ;
#define debugSnoopBlocks_3b ;
#define debugSnoopBlocks_4 ;
#define debugSnoopBlocks_5 ;
#endif // not snoopBlocks

#ifdef snoopBlocks

#define debugSnoopBlocks_1                                                   \
	fprintf (stderr, "===== searching for alignment blocks =====\n");

#define debugSnoopBlocks_2                                                   \
	fprintf (stderr, "discarding alignment block [%8p]"                      \
	                 " b " unsposFmt " " unsposFmt                           \
	                 " e " unsposFmt " " unsposFmt                           \
	                 " s " scoreFmtSimple "\n",                              \
	                 mp, mp->pos1, mp->pos2, mp->end1, mp->end2, mp->align->s);

#define debugSnoopBlocks_3                                                   \
	fprintf (stderr, "===== collecting alignment blocks =====\n");

#define debugSnoopBlocks_3b                                                  \
	fprintf (stderr, "===== discarding alignment blocks =====\n");

#define debugSnoopBlocks_4                                                   \
	fprintf (stderr, "keeping alignment block [%8p -> %8p]"                  \
	                 " b " unsposFmt " " unsposFmt                           \
	                 " e " unsposFmt " " unsposFmt                           \
	                 " s " scoreFmtSimple "\n",                              \
	                 mp, mp->align,                                          \
	                 mp->pos1, mp->pos2, mp->end1, mp->end2, mp->align->s);

#define debugSnoopBlocks_5                                                   \
	fprintf (stderr, "discarding alignment block [%8p]"                      \
	                 " b " unsposFmt " " unsposFmt                           \
	                 " e " unsposFmt " " unsposFmt                           \
	                 " s " scoreFmtSimple "\n",                              \
	                 mp, mp->pos1, mp->pos2, mp->end1, mp->end2, mp->align->s);

#endif // snoopBlocks


//=== stuff for snoopSubprobs ===

#ifndef snoopSubprobs
#define debugSnoopSubprobs_1 ;
#endif // not snoopSubprobs

#ifdef snoopSubprobs

#define debugSnoopSubprobs_1                                                 \
	snoopSubprobsSeq1 = seq1;                                                \
	snoopSubprobsSeq2 = seq2;

#endif // snoopSubprobs


//=== stuff for snoopBatches ===

#ifndef snoopBatches
#define debugSnoopBatches_1 ;
#endif // not snoopBatches

#ifdef snoopBatches

#define debugSnoopBatches_1                                                  \
	if (doHspsInBatches)                                                     \
		{                                                                    \
		partition* batPart = segBatches->batch[batIx].part;                  \
		fprintf (stderr, "batch[%u] %u..%u",                                 \
		                 batIx, startSegIx, endSegIx-1);                     \
		if (batPart != NULL)                                                 \
			fprintf (stderr, " " unsposFmt ".." unsposFmt,                   \
			                 batPart->sepBefore+1, batPart->sepAfter);       \
		fprintf (stderr, "\n");                                              \
		}

#endif // snoopBatches


//=== stuff for tryout ===

#ifndef tryout
#define debugTriviality_1 ;
#define debugTriviality_2 ;
#define debugTriviality_3 ;
#define debugTriviality_4 ;
#define debugTriviality_5 ;
#define debugTriviality_6 ;
#endif // not tryout

#ifdef tryout

#define debugTriviality_1                                                    \
	if (gapped_extend_dbgTriviality)                                         \
		{                                                                    \
		fprintf (stderr, "trivial?: \"%s\" " unsposFmt " \"%s\" " unsposFmt "\n", \
						 name1, len1, name2, len2);                          \
		}

#define debugTriviality_2                                                    \
	if (gapped_extend_dbgTriviality)                                         \
		{                                                                    \
		fprintf (stderr, "  sequence lengths differ\n");                     \
		}

#define debugTriviality_3                                                    \
	if (gapped_extend_dbgTriviality)                                         \
		{                                                                    \
		fprintf (stderr, "  alignment lengths differ\n");                    \
		}

#define debugTriviality_4                                                    \
	if (gapped_extend_dbgTriviality)                                         \
		{                                                                    \
		fprintf (stderr, "  sequence names differ\n");                       \
		}

#define debugTriviality_5                                                    \
	if (gapped_extend_dbgTriviality)                                         \
		{                                                                    \
		fprintf (stderr, "  alignment content differs\n");                   \
		}

#define debugTriviality_6                                                    \
	if (gapped_extend_dbgTriviality)                                         \
		{                                                                    \
		fprintf (stderr, "  it's trivial!\n");                               \
		}

#endif // tryout


//=== stuff for dbgTimingGappedExtend ===

#ifdef dbgTimingGappedExtend
void gapped_extend_timing_report
   (arg_dont_complain(FILE* f))
	{
	dbg_timing_gapped_extend_report (f, debugClockAboveBelow,         "total time in above_below()");
	dbg_timing_gapped_extend_report (f, debugClockLeftRight,          "total time in left_right()");
	dbg_timing_gapped_extend_report (f, debugClockYdropAlign,         "total time in ydrop_align()");
	dbg_timing_gapped_extend_report (f, debugClockYdropOneSidedAlign, "    ydrop_one_sided_align()");
	dbg_timing_gapped_extend_report (f, debugClockUpdateLrBounds,     "    update_lr_bounds()");
	dbg_timing_gapped_extend_report (f, debugClockNextSweepSeg,       "    next_sweep_seg()");
	dbg_timing_gapped_extend_report (f, debugClockPrevSweepSeg,       "    prev_sweep_seg()");
	dbg_timing_gapped_extend_report (f, debugClockUpdateActiveSegs,   "    update_active_segs()");
	dbg_timing_gapped_extend_report (f, debugClockFilterActiveSegs,   "    filter_active_segs()");
	}
#endif // dbgTimingGappedExtend


//=== stuff for snoopEditScripts ===

#ifndef snoopEditScripts
#define debugSnoopEditScripts_1 ;
#define debugSnoopEditScripts_2 ;
#define debugSnoopEditScripts_3 ;
#define debugSnoopEditScripts_4 ;
#define debugSnoopEditScripts_5 ;
#endif // not snoopEditScripts

#ifdef snoopEditScripts

#define debugSnoopEditScripts_1                                              \
	fprintf (stderr, "(adding full length trivial alignment)\n");

#define debugSnoopEditScripts_2                                              \
	fprintf (stderr, "(adding full length trivial alignment vs. partition %u)\n", \
	                 trivialPartIx);

#define debugSnoopEditScripts_3                                              \
	fprintf (stderr, "(adding trivial alignment for partition %u)\n",        \
	                 partIx);

#define debugSnoopEditScripts_4                                              \
	{                                                                        \
	char*    opName[4] = { "?", "I", "D", "S" };                             \
	alignel* aa = mp->align;                                                 \
	u32      opIx, op, rpt;                                                  \
	fprintf (stderr, "  " unsposDotsFmt " vs " unsposDotsFmt                 \
	                 " (diag " sgnposFmt ")"                                 \
	                 " score=" scoreFmt,                                     \
	                 aa->beg1, aa->end1, aa->beg2, aa->end2,                 \
	                 diagNumber(aa->beg1,aa->beg2),                          \
	                 aa->s);                                                 \
	if (aa->isTrivial) fprintf (stderr, " (trivial)");                       \
	fprintf (stderr, "\n   ");                                               \
	for (opIx=0 ; opIx<aa->script->len ; opIx++)                             \
		{                                                                    \
		op  = edit_op_operation (aa->script->op[opIx]);                      \
		rpt = edit_op_repeat    (aa->script->op[opIx]);                      \
		fprintf (stderr, " %dx%s", rpt, opName[op]);                         \
		}                                                                    \
	fprintf (stderr, "\n");                                                  \
	}

#define debugSnoopEditScripts_5                                              \
	fprintf (stderr, "  (alignment is empty)\n");

#endif // snoopEditScripts


//=== stuff for snoopSpecialHsp ===

#ifndef snoopSpecialHsp
#define debugsnoopSpecialHsp_1 ;
#endif // not snoopSpecialHsp

#ifdef snoopSpecialHsp

#define debugsnoopSpecialHsp_1                                               \
	{                                                                        \
	if ((mp->pos1 != specialPosA) || (mp->pos2 != specialPosB))              \
		{                                                                    \
		fprintf (stderr,"  Ignoring msp[%3d] " unsposSlashFmt " " unsposSlashFmt "\n", \
		                i, mp->pos1+1, mp->pos2+1, mp->end1, mp->end2);      \
		continue;                                                            \
		}                                                                    \
	}

#endif // snoopSpecialHsp


//=== finally, the actual function gapped_extend() ===

alignel* gapped_extend
   (seq*			seq1,
	u8*				rev1,
	seq*			seq2,
	u8*				rev2,
	int				inhibitTrivial,
	scoreset*		scoring,
	segtable*		anchors,
	tback*			tb,
	int				allBounds,
	score			yDrop,
	int				trimToPeak,
	sthresh			scoreThresh,
	u64				maxPairedBases,
	int				overlyPairedWarn,
	int				overlyPairedKeep)
	{
	seqpartition*	sp1 = &seq1->partition;
	seqpartition*	sp2 = &seq2->partition;
	partition*		p1, *p2;
	galign**		msp;
	alignel*		a;
	score			s;
	alignio			io;
	galign*			mp, *mpNext;
	galign*			orderBegInc, *orderEndDec;
	alignel*		head, *last;
	aliseg*			bp, *bq;
	u32				i;
	unspos			pos1, pos2, len1, len2;
	partition*		part;
	int				partitionedTriviality, delayedCheckForTrivial;
	int				doHspsInBatches;
	sbtable*		segBatches;
	u32				batIx, startSegIx, endSegIx, partIx;
	int				trivialPartIx = -1;
	u32				freeSlot;
	u64				pairedBases = 0, newPairedBases;

	orderBegInc = orderEndDec = NULL;	// (compiler appeasement)

	if (scoreThresh.t != 'S')
		suicidef ("gapped_extend can't handle score threshold %s",
		          score_thresh_to_string (&scoreThresh));

	seg_arena_reset (&tls_seg_arena);
	tls_seg_arena.active = 1;
	sp_idx_init (&tls_sp_idx, seq1->len, anchors ? anchors->len : 0u);

	// create a gapped alignment table containing one entry for each HSP (plus
	// an additional slot for each possible trivial self-alignment-- see
	// note (1) in init_from_anchors);  note that batched_segments sorts the
	// HSPs in descreasing score order (per batch)

	doHspsInBatches = false;
	if (gapped_extend_dbgAllowBatches)
		doHspsInBatches = (sp1->p != NULL);  // (seq1 is partitioned)

	if (!doHspsInBatches) segBatches = batched_segments (anchors, NULL);
	                 else segBatches = batched_segments (anchors, sp1);

	if ((sp1->p == NULL) || (sp2->p == NULL))
	 	msp = init_from_anchors (anchors, 1);
	else
		{
		u32 numExtraSlots = sp1->len;
		if (sp2->len < numExtraSlots) numExtraSlots = sp2->len;
		msp = init_from_anchors (anchors, numExtraSlots);
		}

	debugSnoopAnchors_1;
	debugSnoopBlocks_1;
	debugSnoopSubprobs_1;

	// set up the "io" block, which is used for communication with lower-level
	// routines.

	io.seq1 = seq1->v;
	io.seq2 = seq2->v;
	io.rev1 = rev1;
	io.rev2 = rev2;
	io.low1 = 0;   io.len1 = io.high1 = seq1->len;
	io.low2 = 0;   io.len2 = io.high2 = seq2->len;

	io.scoring    = scoring;
	io.yDrop      = yDrop;
	io.trimToPeak = trimToPeak;

	if (tb == NULL)
		suicide ("gapped_extend was given a NULL traceback pointer.");
	io.tb = tb;

	// special case check for trivial alignments of identical sequences; if the
	// two sequences are identical, we add the trivial self alignment to the
	// table immediately (so it can prevent some other alignment near the main
	// diagonal from merging with major portions of the trivial alignment);
	// note that if trivial alignments aren't desired we will discard them
	// later, after we've extended all the other anchors
	//
	// see note (1) in init_from_anchors-- the gapped alignment table has
	// extra slots to allow for the addition of these trivial self-alignments;
	// there is one extra slot for min(nTarget,nQuery), where e.g. nTarget is
	// the number of partitions in the target (or 1, if it is not partitioned).
	//
	// the check for trivialty becomes more complicated if we are dealing with
	// partitioned sequences
	//
	// also note that the more complicated test provides *no guarantee* that
	// it will prevent other other alignments from merging into the diagonal;
	// it is possible that two identical sequences will end up with an aligment
	// that only has part of the main diagonal, and no alignment covering the
	// complete main diagonal;  the author does not consider this a significant
	// failure because it can only happen when the user does *not* tell the
	// program she is doing a self-alignment

	partitionedTriviality  = false;
	delayedCheckForTrivial = ((inhibitTrivial)
	                       && ((sp1->p != NULL) || (sp2->p != NULL)));

	if ((sp1->p != NULL)  // (seq1 is partitioned)
	 && (sp2->p == NULL)) // (seq2 is not partitioned)
	 	{
		// $$$ this could be modified to check seq2 vs *every* partition in
		// $$$ .. seq1, but would require some restructuring of the code;  we
		// $$$ .. don't expect there are several identical sequences in seq1
		trivialPartIx = identical_partition_of_sequence (seq1, seq2);
		partitionedTriviality  = (trivialPartIx != -1);
		delayedCheckForTrivial = (inhibitTrivial) && (!partitionedTriviality);
		}
	else if ((sp1->p != NULL)  // (seq1 is partitioned)
	      && (sp2->p != NULL)) // (seq2 is partitioned)
	 	{
		// $$$ this could be modified to check every partition in seq1 vs every
		// $$$ .. partition in seq2, but would require some restructuring of the
		// $$$ .. code;  we don't expect seq2 to be partitioned in normal use;
		// $$$ .. moreover, this would require *many* more slots in the gapped
		// $$$ .. alignment table
		partitionedTriviality  = identical_partitioned_sequences (seq1, seq2);
		delayedCheckForTrivial = (inhibitTrivial) && (!partitionedTriviality);
		}

	if (!doHspsInBatches)					// empty the list of bounding
		orderBegInc = orderEndDec = NULL;	// ..  alignments

	if ((sp1->p == NULL)  // (seq1 is not partitioned)
	 && (sp2->p == NULL)  // (seq2 is not partitioned)
	 && (identical_sequences (seq1, seq2, scoring, &s)))
		{
		if (doHspsInBatches)
			suicidef ("internal error, attempt to add trivial self-alignment with batches in play");

		freeSlot = anchors->len;
		mp = msp[freeSlot];
		mp->pos1 = mp->pos2 = 0;
		mp->end1 = mp->end2 = seq1->len-1;
	    mp->leftAlign1 =
		    mp->leftAlign2 =
		    mp->rightAlign1 =
		    mp->rightAlign2 = NULL;
		mp->leftSeg1 =
		    mp->leftSeg2 =
		    mp->rightSeg1 =
		    mp->rightSeg2 = NULL;
		mp->firstSeg = NULL;
		save_seg (mp, mp->pos1, mp->pos2, mp->end1, mp->end2);
		insert_align(mp, &orderBegInc, &orderEndDec);
		mp->lastSeg = mp->firstSeg;
		mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;
		a = mp->align = malloc_or_die ("gapped_extend", sizeof(alignel));
		a->script = edit_script_new();
		edit_script_sub (&a->script, seq1->len);
		a->beg1 = a->beg2 = 1;
		a->end1 = a->end2 = seq1->len;
		a->seq1 = seq1->v;
		a->seq2 = seq2->v;
		if (s < scoreThresh.s) a->s = scoreThresh.s; // so it won't be discarded
		                  else a->s = s;
		a->next = NULL;
		a->isTrivial = true;
		debugSnoopEditScripts_1;
		debugSnoopEditScripts_4;
		}

	else if ((partitionedTriviality)
	      && (sp2->p == NULL)) // (seq2 is not partitioned)
		{
		if (doHspsInBatches)
			suicidef ("internal error, attempt to add trivial self-alignment with batches in play");

		freeSlot = anchors->len;
		p1 = &sp1->p[trivialPartIx];
		s = score_identical_partition_of (seq1, seq2, p1, scoring);
		mp = msp[freeSlot];
		mp->pos1 = p1->sepBefore + 1;
		mp->pos2 = 0;
		mp->end1 = p1->sepAfter  - 1;
		mp->end2 = seq2->len - 1;
		mp->leftAlign1 =
			mp->leftAlign2 =
			mp->rightAlign1 =
			mp->rightAlign2 = NULL;
		mp->leftSeg1 =
			mp->leftSeg2 =
			mp->rightSeg1 =
			mp->rightSeg2 = NULL;
		mp->firstSeg = NULL;
		save_seg (mp, mp->pos1, mp->pos2, mp->end1, mp->end2);
		insert_align(mp, &orderBegInc, &orderEndDec);
		mp->lastSeg = mp->firstSeg;
		mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;
		a = mp->align = malloc_or_die ("gapped_extend", sizeof(alignel));
		a->script = edit_script_new();
		edit_script_sub (&a->script, seq2->len);
		a->beg1 = p1->sepBefore + 2;
		a->beg2 = 1;
		a->end1 = p1->sepAfter;
		a->end2 = seq2->len;
		a->seq1 = seq1->v;
		a->seq2 = seq2->v;
		if (s < scoreThresh.s) a->s = scoreThresh.s; // so it won't be discarded
						  else a->s = s;
		a->next = NULL;
		a->isTrivial = true;
		debugSnoopEditScripts_2;
		debugSnoopEditScripts_4;
		}

	else if ((partitionedTriviality)
	      && (sp2->p != NULL)) // (seq2 is partitioned)
		{
		if (doHspsInBatches)
			suicidef ("internal error, attempt to add trivial self-alignment with batches in play");

		freeSlot = anchors->len;
		for (partIx=0 ; partIx<sp1->len ; partIx++)
			{
			p1 = &sp1->p[partIx];
			p2 = &sp2->p[partIx];
			s = score_identical_partition (seq1, seq2, p1, p2, scoring);
			mp = msp[freeSlot++];
			mp->pos1 = p1->sepBefore + 1;
			mp->pos2 = p2->sepBefore + 1;
			mp->end1 = p1->sepAfter  - 1;
			mp->end2 = p2->sepAfter  - 1;
			mp->leftAlign1 =
			    mp->leftAlign2 =
			    mp->rightAlign1 =
			    mp->rightAlign2 = NULL;
			mp->leftSeg1 =
			    mp->leftSeg2 =
			    mp->rightSeg1 =
			    mp->rightSeg2 = NULL;
			mp->firstSeg = NULL;
			save_seg (mp, mp->pos1, mp->pos2, mp->end1, mp->end2);
			insert_align(mp, &orderBegInc, &orderEndDec);
			mp->lastSeg = mp->firstSeg;
			mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;
			a = mp->align = malloc_or_die ("gapped_extend", sizeof(alignel));
			a->script = edit_script_new();
			edit_script_sub (&a->script, p1->sepAfter - (p1->sepBefore+1));
			a->beg1 = p1->sepBefore + 2;
			a->beg2 = p2->sepBefore + 2;
			a->end1 = p1->sepAfter;
			a->end2 = p2->sepAfter;
			a->seq1 = seq1->v;
			a->seq2 = seq2->v;
			if (s < scoreThresh.s) a->s = scoreThresh.s; // so it won't be discarded
			                  else a->s = s;
			a->next = NULL;
			a->isTrivial = true;
			debugSnoopEditScripts_3;
			debugSnoopEditScripts_4;
			}
		}

	// process each batch of anchors

	head = last = NULL;	// (initialize the list of qualifying gapped alignments)

	for (batIx=0 ; batIx<segBatches->len ; batIx++)
		{
		startSegIx = segBatches->batch[batIx].start;
		endSegIx   = segBatches->batch[batIx].end;
		debugSnoopBatches_1;

		if (doHspsInBatches)					// empty the list of bounding
			{
			orderBegInc = orderEndDec = NULL;	// .. alignments, for this batch
			sp_idx_clear_batch (&tls_sp_idx);
			}

		// convert each anchor in this batch to a gapped extension, processing
		// the anchors from high score to low (they've previously been sorted
		// into that order)

		for (i=startSegIx ; i<endSegIx ; i++)
			{
			mp = msp[i];

			if ((gapped_extend_dbgAnchorsProgress != 0) && (i % gapped_extend_dbgAnchorsProgress == 0))
				{
				int reportStrand = true;
				fprintf (stderr, "processing");
				if ((seq2->shortHeader != NULL) && (!seq2->useFullNames))
					fprintf (stderr, " %s", seq2->shortHeader);
				else if (seq2->header != NULL)
					fprintf (stderr, " %s", seq2->header);
				else
					reportStrand = false;
				if (reportStrand)
					{
					if (seq2->revCompFlags == rcf_comp)
						fprintf (stderr, "(complement)");
					else if (seq2->revCompFlags == rcf_rev)
						fprintf (stderr, "(reverse)");
					else if (seq2->revCompFlags == rcf_revcomp)
						fprintf (stderr, "-");
					else
						fprintf (stderr, "+");
					}
				fprintf (stderr, " anchor #%u (%.2f%% of %u) hspId=" u64Fmt "\n",
								 i+1, 100.0*i/anchors->len, anchors->len, mp->hspId);
				}

			debugGappedExtendVerbosity_1;
			debugSnoopAnchorToGapped_1;
			debugsnoopSpecialHsp_1;

			// find the horizontal bounding alignments/segments of this anchor

			if (!msp_left_right (orderBegInc, mp))
				continue;		// (an earlier alignment contains this anchor)

			io.leftAlign  = mp->leftAlign1;
			io.rightAlign = mp->rightAlign1;
			io.leftSeg    = mp->leftSeg1;
			io.rightSeg   = mp->rightSeg1;

			// find the closest alignments ending before or starting after this
			// anchor

			debugSnoopAnchorToGapped_2;
			io.anchor1 = mp->pos1;
			io.anchor2 = mp->pos2;
			io.hspId   = mp->hspId;
			dbg_timing_gapped_extend_sub (debugClockAboveBelow);
			get_above_below (&io, orderBegInc, orderEndDec);
			dbg_timing_gapped_extend_add (debugClockAboveBelow);

			// if either sequence is partitioned, figure out the limits of the
			// partition containing this anchor

			if (segBatches->batch[batIx].part != NULL)
				{ p1 = segBatches->batch[batIx].part;  goto set_limits1; }
			else if (sp1->p != NULL)
				{
				p1 = lookup_partition (seq1, io.anchor1);
			set_limits1:
				io.low1  = p1->sepBefore + 1;
				io.high1 = p1->sepAfter;
				}

			if (sp2->p != NULL)
				{
				p2 = lookup_partition (seq2, io.anchor2);
				io.low2  = p2->sepBefore + 1;
				io.high2 = p2->sepAfter;
				}

			// if we have a chore, further restrict the limits to the chore

			if (seq2->choresFile != NULL)
				{
				interval tInt = seq2->chore.targetInterval;
				interval qInt = seq2->chore.queryInterval;
				if (tInt.s > io.low1)  io.low1  = tInt.s;
				if (tInt.e < io.high1) io.high1 = tInt.e;
				if (qInt.s > io.low2)  io.low2  = qInt.s;
				if (qInt.e < io.high2) io.high2 = qInt.e;
				}

			// extend this anchor into a gapped alignment, in both directions

			dbg_timing_gapped_extend_sub (debugClockYdropAlign);
			ydrop_align (&io);
			dbg_timing_gapped_extend_add (debugClockYdropAlign);

			debugSnoopAnchorToGapped_3;
			mp->align = format_alignment (&io, mp);
			mp->pos1  = io.start1;
			mp->pos2  = io.start2;
			mp->end1  = io.stop1;
			mp->end2  = io.stop2;

			if (mp->firstSeg == NULL)	// (the gapped alignment is empty,
				{						//  .. so skip it)
				debugSnoopEditScripts_5;
				continue;
				}

			debugSnoopEditScripts_4;

			// record the alignment's tail and detach the circular pointer

			mp->lastSeg = mp->firstSeg->prevSeg;
			mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;

			// if this alignment doesn't meet the score threshold, discard it
			// now;  otherwise, save it and use it to bound subsequent gapped
			// extensions;  note that in blastz, the alignment was *always*
			// used as a bound (regardless of whether it met score threshold),
			// and we provide that functionality if allBounds is true (in which
			// case the low-scoring alignments are discarded later)

			if ((!allBounds) && (mp->align->s < scoreThresh.s))
				{
				debugGappedExtendDbgShowIdentity_1;
				debugSnoopBlocks_2;
				free_align_list (mp->align);

				if (!tls_seg_arena.active)
					{
					for (bp=mp->firstSeg ; bp!=NULL ; bp=bq)
						{ bq = bp->nextSeg;  free_if_valid ("gapped_extend seg", bp); }
					}

				continue;
				}

			// record the horizontal bounding alignments/segments of this
			// anchor's gapped extension, and insert it into the vertically
			// ordered alignment lists

			dbg_timing_gapped_extend_sub (debugClockLeftRight);
			align_left_right (orderBegInc, mp);
			insert_align (mp, &orderBegInc, &orderEndDec);
			dbg_timing_gapped_extend_add (debugClockLeftRight);

			// if we have a limit on the number of paired bases we'll
			// accept, check for that now;  if we've exceeded the limit,
			// we just stop processing HSPs

			if (maxPairedBases > 0)
				{
				newPairedBases = count_paired_bases (mp);
				pairedBases += newPairedBases;
				//fprintf (stderr, "paired bases: %s of %s\n",
				//                  commatize(newPairedBases),
				//                  commatize(pairedBases));
				if (pairedBases > maxPairedBases)
					{
					if (overlyPairedWarn)
						warn_for_paired_bases_limit (seq2, maxPairedBases,
													 overlyPairedKeep);
					if (!overlyPairedKeep) goto discard_alignments;
					break;  // exit the HSP loop
					}
				}

			debugGappedExtendVerbosity_2;
			}

		// link the high scoring alignments together into a list;  discard the
		// trivial self-alignment if it isn't wanted, and discard any alignments
		// that don't meet the score threshold
		// note that unless allBounds is true (blastz compatibility), there will
		// be no low-scoring alignments to discard here
		// also note that if we have more than one batch, the self-alignment
		// won't be here, so we don't have to worry that we'll discard it too
		// early (but since we like to worry, we do check for that case)

		debugSnoopBlocks_3

		for (mp=orderBegInc; mp!=NULL ; mp=mpNext)
			{
			mpNext = mp->next;
			if (mp->align->s < scoreThresh.s)
				{
				debugGappedExtendDbgShowIdentity_2;
				goto free_up_all;
				}
			if ((inhibitTrivial) && (mp->align->isTrivial))
				goto free_up_all;
			else if (delayedCheckForTrivial)
				{
				aliseg* seg = mp->firstSeg;
				char*   name1, *name2;

				if (mp->lastSeg != seg) goto not_trivial;
				if (seg->type != diagSeg) goto not_trivial;

				if (doHspsInBatches)
					suicidef ("internal error, attempt to discard trivial self-alignment with batches in play");

				if (sp1->p == NULL)
					{
					name1 = seq1->header;
					len1  = seq1->trueLen;
					if ((name1 != NULL) && (name1[0] == '>'))
						name1 = skip_whitespace(name1+1);
					}
				else if (segBatches->batch[batIx].part != NULL)
					{ p1 = segBatches->batch[batIx].part;  goto set_name1; }
				else
					{
					p1 = lookup_partition (seq1, mp->pos1);
				set_name1:
					name1 = &sp1->pool[p1->header];
					len1  = p1->trueLen;
					}

				if (sp2->p == NULL)
					{
					name2 = seq2->header;
					len2  = seq2->trueLen;
					if ((name2 != NULL) && (name2[0] == '>'))
						name2 = skip_whitespace(name2+1);
					}
				else
					{
					p2    = lookup_partition (seq2, mp->pos2);
					name2 = &sp2->pool[p2->header];
					len2  = p2->trueLen;
					}

				debugTriviality_1;

				if (len1 != len2)
					{ debugTriviality_2;  goto not_trivial; }
				if (mp->end1+1 - mp->pos1 != len1)
					{ debugTriviality_3;  goto not_trivial; }
				if (strcmp (name1, name2) != 0)
					{ debugTriviality_4;  goto not_trivial; }

				for (pos1=mp->pos1,pos2=mp->pos2 ; pos1<=mp->end1 ; pos1++,pos2++)
					{
					if (seq1->v[pos1] != seq2->v[pos2])
						{ debugTriviality_5;  goto not_trivial; }
					}

				debugTriviality_6;
				goto free_up_all;
				}
		not_trivial:

			if (head == NULL) head = last       = mp->align;
						 else last = last->next = mp->align;
			debugGappedExtendDbgShowIdentity_3;
			debugSnoopBlocks_4;
			goto free_up_segments;

			// discard an alignment block

		free_up_all:

			debugSnoopBlocks_5;
			free_align_list (mp->align);
			// (fall thru to free_up_segments)

			// discard an alignment block's segments

		free_up_segments:
			if (!tls_seg_arena.active)
				{
				for (bp=mp->firstSeg ; bp!=NULL ; bp=bq)
					{ bq = bp->nextSeg;  free_if_valid ("gapped_extend seg", bp); }
				}
			}

		}

	debugSnoopAnchorToGapped_4;

	tls_seg_arena.active = 0;
	tls_sp_idx.active = 0;
	free_if_valid ("gapped_extend msp[]", msp);

	return head;

	//////////
	// failure exit
	//////////

	// discard all alignments we found

discard_alignments:

	debugSnoopBlocks_3b

	for (mp=orderBegInc; mp!=NULL ; mp=mpNext)
		{
		mpNext = mp->next;

		// discard an alignment block and its segments

		debugSnoopBlocks_5;
		free_align_list (mp->align);

		if (!tls_seg_arena.active)
			{
			for (bp=mp->firstSeg ; bp!=NULL ; bp=bq)
				{ bq = bp->nextSeg;  free_if_valid ("gapped_extend seg", bp); }
			}
		}

	debugSnoopAnchorToGapped_5;

	tls_seg_arena.active = 0;
	tls_sp_idx.active = 0;
	free_if_valid ("gapped_extend msp[]", msp);

	return NULL;
	}

//----------
//
// batched_segments--
//	Separate a list of segments in batches relative to a partitioned sequence.
//	Conceptually we produce one batch per partition.  But if a partition
//	contains no segment, it is just left out of the batch table.
//
//----------
//
// Arguments:
//	segtable*		anchors:	The anchors.  Note that these well be reordered
//								.. by this routine, so that every batch is
//								.. sorted by descreasing score.
//	seqpartition*	sp:			The partitioning to separate by.  This should
//								.. relate to sequence 1.  A special value of
//								.. NULL indicates that partitioning is not
//								.. wanted, so we should treat the whole segment
//								.. table as a single batch.
//
// Returns:
//	A pointer to the batch table.  This is allocated data, which the caller
//	must eventually dispose of by calling free_segment_batches().
//
//----------

static _Thread_local sbtable* _segBatches = NULL;

static sbtable* batched_segments
   (segtable*		anchors,
	seqpartition*	sp)
	{
	u32				entriesNeeded;
	size_t			bytesNeeded;
	partition*		part;
	segment*		anc;
	unspos			pEnd;
	u32				batIx, partIx, ancIx;
	u32				startIx, endIx;

	// allocate the batch table, or resize it if it's not big enough
	// nota bene: (as of this writing), we don't expect realloc to ever occur,
	//            because the sequence that we're partitioning with is the same
	//            one through the entire program;  that may change in the future

	if (sp == NULL) entriesNeeded = 1;
	           else entriesNeeded = sp->len;
	bytesNeeded = sbtable_bytes (entriesNeeded);

	if (_segBatches == NULL)
		{
		_segBatches = (sbtable*) malloc_or_die ("batched_segments", bytesNeeded);
		_segBatches->size = entriesNeeded;
		}
	else if (entriesNeeded > _segBatches->size)
		{
		_segBatches = (sbtable*) realloc_or_die ("batched_segments", _segBatches, bytesNeeded);
		_segBatches->size = entriesNeeded;
		}

	// if we don't have a partitioned sequence, create one batch convering the
	// entire segment list

	if (sp == NULL)
		{
		_segBatches->batch[0].part  = NULL;
		_segBatches->batch[0].start = 0;
		_segBatches->batch[0].end   = anchors->len;
		_segBatches->len = 1;

		sort_segments (anchors, qSegmentsByDecreasingScore);
		}

	// otherwise, create batches, dividing the segments by partition;  note
	// that we assume each segment is contained within a single partition

	else
		{
		sort_segments (anchors, qSegmentsByPos1);

		batIx = 0;
		ancIx = 0;  anc = &anchors->seg[ancIx];
		for (partIx=0 ; partIx<sp->len ; partIx++)
			{
			if (ancIx >= anchors->len) break;

			part = &sp->p[partIx];
			pEnd = part->sepAfter;
			if (pEnd < anc->pos1 + anc->length) continue;

			_segBatches->batch[batIx].part  = part;
			_segBatches->batch[batIx].start = startIx = ancIx++;  anc++;
			while ((ancIx < anchors->len)
			    && (pEnd >= anc->pos1 + anc->length))
				{ ancIx++;  anc++; }

			_segBatches->batch[batIx].end = endIx = ancIx;
			batIx++;

			sort_some_segments (anchors, startIx, endIx,
			                    qSegmentsByDecreasingScore);
			}

		_segBatches->len = batIx;
		}

	return _segBatches;
	}

//----------
//
// free_segment_batches--
//	Dispose of memory alloceted by batched_segments().
//
//----------
//
// Arguments:
//	(none)
//
// Returns:
//	(nothing)
//
//----------

void free_segment_batches (void)
	{
	free_if_valid ("free_segment_batches", _segBatches);
	_segBatches = NULL;
	seg_arena_free_all (&tls_seg_arena);
	sp_idx_free_all (&tls_sp_idx);
	}

//----------
//
// init_from_anchors--
//	Initialize a gapped alignments set from a set of anchors.
//
//----------
//
// Arguments:
//	segtable*	anchors:		The anchors, which we will expand into gapped
//								.. alignment records, intitally as single
//								.. points.
//	u32			numExtraSlots:	The number of extra slots to add (see note 1
//								.. below)
//
// Returns:
//	A pointer to newly allocated data (see description below);  failures result
//	in program fatality.  The caller must eventually dispose of the table, with
//	a call to free().
//
// Data Description:
//	The allocated data is an array of pointers to galign blocks.  It is
//	allocated as a single block from the heap (which is why it can be freed wih
//	a simple call to free).  The first N locations form the array, and the data
//	following that contains the galign blocks.
//
//----------
//
// Notes:
//
// (1)	We allocate extra slots in the gapped alignment table, to allow a
//		trivial self-alignments to be added later.  If the target sequence is
//		*not* partitioned, there will be at most one trivial alignment and we
//		add only one extra slot.  The same is true if the query is *not*
//		partitioned.  If both target and query are partitioned, there can be
//		a trivial alignment for each partition in whichever has fewer
//		partitions, so we add that many extra slots.  We push this determination
//		back to the caller, who must provide the value for numExtraSlots.
//
// (2)	We only copy pos1/pos2 from the anchors.  We ignore the length and
//		don't set end1/end2.  The expectation is that the anchors are single
//		points without length-- upstream code should have reduced them to
//		single points, and initial downstream code only uses pos1/pos2.
//
//----------

static galign** init_from_anchors
   (segtable*	anchors,
	u32			numExtraSlots)
	{
	int			numAnchors, numSlots, ix;
	u32			bytesNeeded, bytesPointers, bytesBlocks;
	galign**	snakes, *snake;
	segment*	anchor;

	numAnchors = anchors->len;
	numSlots   = numAnchors + numExtraSlots;

	// allocate;  note that we allocate extra slots as per note (1) above
	// $$$ Why is zalloc used here instead of malloc?  If the table is large,
	// $$$ .. zalloc will spec significant time zeroing it, but why is that
	// $$$ .. necessary?  This sets the anchor's length to zero, but would it
	// $$$ .. be more efficient to set that explicitely, so that we don't waste
	// $$$ .. time clearing out the extra slots which are often not used?

	bytesPointers =  round_up_16 (numSlots * sizeof(galign*));
	if ((u32max-16) / sizeof(galign) < (u32) numSlots) goto overflow1;
	bytesBlocks   =  round_up_16 (numSlots * sizeof(galign));
	bytesNeeded   =  bytesPointers;
	bytesNeeded   += bytesBlocks;  if (bytesNeeded < bytesBlocks) goto overflow2;

	snakes = (galign**) zalloc_or_die ("init_from_anchors", bytesNeeded);
	gapped_extend_count_stat (zallocCallsA);
	gapped_extend_add_stat   (zallocTotalA, bytesNeeded);

	// hook up pointers;  this links the array of N pointers to the actual
	// blocks

	snakes[0] = (galign*) (((char*) snakes) + bytesPointers);

	for (ix=1 ; ix<numSlots ; ix++)
		snakes[ix] = snakes[ix-1]+1;

	// initialize the pos1/pos2 values of the first N blocks, corresponding
	// to the anchors

	for (ix=0 ; ix<numAnchors ; ix++)
		{
		snake  = snakes[ix];
		anchor = &anchors->seg[ix];
		snake->pos1  = anchor->pos1;
		snake->pos2  = anchor->pos2;
		snake->hspId = anchor->hspId;
		}

	return snakes;

// failure exits

#define suggestions " consider raising scoring threshold (--hspthresh or --exact)" \
                    " or breaking your target sequence into smaller pieces"

overflow1:
	suicidef ("in init_from_anchors(), structure size would exceed 2^32"
	          " (%u + %u*%u)\n"
	          suggestions,
	          bytesPointers, sizeof(galign), numSlots);
	return NULL; // (doesn't get here)

overflow2:
	suicidef ("in init_from_anchors(), structure size exceeds 2^32"
	          " (%u + %u)\n"
	          suggestions,
	          bytesPointers, bytesBlocks);

	return NULL; // (doesn't get here)
	}

//----------
//
// identical_sequences--
//	Determine if two sequences are identical for practical purposes.
//
//----------
//
// Arguments:
//	seq*		seq1:		One sequence
//	seq*		seq2:		The other sequence.
//	scoreset*	scoring:	The scoring scheme to use.  This may be NULL if the
//							.. caller isn't interested in the score.
//	score*		s:			Place to return the score.  This may be NULL.
//
// Returns:
//  true if the sequences are identical, but allowing differences in upper/lower
//	case;  false otherwise.
//
//----------
//
// Notes:
//
// (1)	(this note also applies to score_identical_partition and
//		score_identical_partition_of)
//		When computing the score below we have to consider the possibility
//		of overflow.  For example, if matches are worth 100, then a sequence
//		of length 21.5M will exceed 2^31 and overflow (assuming scores are
//		32-bit ints).  We prevent this by checking whether adding a positve
//		score will overflow.  However, for negative match scores (e.g. N vs N),
//		we simply subtract.  Thus we are assuming that that we won't have so
//		many negative scores that we underflow.
//
//----------

static int identical_sequences
   (seq*			seq1,
	seq*			seq2,
	scoreset*		scoring,
	score*			_s)
	{
	seqpartition*	sp1 = &seq1->partition;
	seqpartition*	sp2 = &seq2->partition;
	u8*				a,   *b;
	u8				aNuc, bNuc;
	score			s, sub;
	unspos			ix;

	if ((sp1->p != NULL) || (sp2->p != NULL))	// one or the
		return false;							// .. other is partitioned

	if ((seq1->fileType == seq_type_qdna) != (seq2->fileType == seq_type_qdna))
		return false;

	if (seq1->len != seq2->len)
		return false;

	if (seq1->revCompFlags != seq2->revCompFlags)
		return false;

	a = seq1->v;
	b = seq2->v;
	s = 0;

	for (ix=0 ; ix<seq1->len ; ix++)
		{
		aNuc = (u8) dna_toupper(a[ix]);
		bNuc = (u8) dna_toupper(b[ix]);
		if (aNuc != bNuc) return false;
		if (scoring == NULL) continue;

		sub = scoring->sub[aNuc][bNuc];		// (see note above about overflow)
		if (s == bestPossibleScore)
			;
		else if ((sub <= 0) || (s < bestPossibleScore - sub))
			s += sub;
		else
			s =  bestPossibleScore;
		}

	if (_s != NULL) *(_s) = s;
	return true;
	}

//----------
//
// identical_partitioned_sequences--
//	Determine if two partitioned sequences are identical for practical purposes.
//
//----------
//
// Arguments:
//	seq*	seq1:	One sequence.
//	seq*	seq2:	The other sequence.
//
// Returns:
//  true if the sequences are identical across their partitions, but allowing
//	differences in upper/lower case;  false otherwise.
//
//----------

static int identical_partitioned_sequences
   (seq*			seq1,
	seq*			seq2)
	{
	seqpartition*	sp1 = &seq1->partition;
	seqpartition*	sp2 = &seq2->partition;
	partition*		p1, *p2;
	u32				partIx;
	u8*				a,   *b;
	u8				aNuc, bNuc;
	unspos			len1, len2, ix;

	if ((sp1->p == NULL) || (sp2->p == NULL))	// one or the other
		return false;							// .. is *not* partitioned

	if ((seq1->fileType == seq_type_qdna) != (seq2->fileType == seq_type_qdna))
		return false;

	if (sp1->len != sp2->len)
		return false;

	if (seq1->revCompFlags != seq2->revCompFlags)
		return false;

	for (partIx=0 ; partIx<sp1->len ; partIx++)
		{
		p1 = &sp1->p[partIx];
		p2 = &sp2->p[partIx];
		len1 = p1->sepAfter - (p1->sepBefore+1);
		len2 = p2->sepAfter - (p2->sepBefore+1);
		if (len1 != len2) return false;

		a = seq1->v + p1->sepBefore+1;
		b = seq2->v + p2->sepBefore+1;
		for (ix=0 ; ix<len1 ; ix++)
			{
			aNuc = (u8) dna_toupper(a[ix]);
			bNuc = (u8) dna_toupper(b[ix]);
			if (aNuc != bNuc) return false;
			}
		}

	return true;
	}

//----------
//
// identical_partition_of_sequence--
//	Determine if a sequence is identical (for practical purposes) to any
//	partition of another sequence.
//
//----------
//
// Arguments:
//	seq*	seq1:	One sequence (partitioned).
//	seq*	seq2:	The other sequence (not partitioned).
//
// Returns:
//	The number of a partition of seq1 that is identical to the entirety of
//	seq2;  -1 if there is no matching partition.
//
//----------
//
//	Notes:
//
//	(1)	In many use cases, this function is useless.  For example, if we are
//		mapping a million short reads (seq2) to a reference genome with tens
//		of chromosomes (seq1), there is no chance that we will get a match.
//		Worse, if the reference is a 100 thousand medium sized coding exons,
//		the time spent search this partition table for a length match, even if
//		no lengths match, can be significant.
//
//		To circumvent this, we #define cache_partition_lengths.  This enables
//		code that computes the range of partition lengths on the first call.
//		Any sequences outside that length range are quickly reported as "no
//		match".
//		
//----------

#define cache_partition_lengths // see note (1)


static int identical_partition_of_sequence
   (seq*			seq1,
	seq*			seq2)
	{
#ifdef cache_partition_lengths // see note (1)
	static _Thread_local seqpartition*	cachedSp1    = NULL;
	static _Thread_local unspos			cachedMinLen = ((unspos) -1);
	static _Thread_local unspos			cachedMaxLen = ((unspos) -1);
#endif // cache_partition_lengths
	seqpartition*	sp1 = &seq1->partition;
	seqpartition*	sp2 = &seq2->partition;
	partition*		p1;
	u32				partIx;
	u8*				a,   *b;
	u8				aNuc, bNuc;
	unspos			len1, len2, ix;
	int				isMatch;

	if (sp1->p == NULL) return -1;		// seq1 is *not* partitioned
	if (sp2->p != NULL) return -1;		// seq2 is partitioned

	if ((seq1->fileType == seq_type_qdna) != (seq2->fileType == seq_type_qdna))
		return -1;

	if (seq1->revCompFlags != seq2->revCompFlags)
		return -1;

	// if this is a previously unseen partitioning, prescan to find the min and
	// max lengths

#ifdef cache_partition_lengths
	if (sp1 != cachedSp1)
		{
		cachedSp1 = sp1;

		partIx = 0;
		p1 = &sp1->p[partIx];
		len1 = p1->sepAfter - (p1->sepBefore+1);
		cachedMinLen = cachedMaxLen = len1;

		for (partIx=1 ; partIx<sp1->len ; partIx++)
			{
			p1 = &sp1->p[partIx];
			len1 = p1->sepAfter - (p1->sepBefore+1);
			if      (len1 < cachedMinLen) cachedMinLen = len1;
			else if (len1 > cachedMaxLen) cachedMaxLen = len1;
			}

		//fprintf (stderr, "partition lengths: " unsposFmt ".." unsposFmt "\n",
		//                 cachedMinLen, cachedMaxLen);
		}
#endif // cache_partition_lengths

	// if the second sequence is shorter or longer than all partitions, there
	// can be no match

	len2 = seq2->len;

#ifdef cache_partition_lengths
	if (sp1 == cachedSp1)
		{
		if ((len2 < cachedMinLen) || (len2 > cachedMaxLen))
			{
			// fprintf (stderr, "length out of range: " unsposFmt "\n", len2);
			return -1;
			}
		}
#endif // cache_partition_lengths

	// otherwise, scan all partitions for a match

	for (partIx=0 ; partIx<sp1->len ; partIx++)
		{
		p1 = &sp1->p[partIx];
		len1 = p1->sepAfter - (p1->sepBefore+1);
		if (len1 != len2) continue;

		a = seq1->v + p1->sepBefore+1;
		b = seq2->v;
		isMatch = true;
		for (ix=0 ; ix<len1 ; ix++)
			{
			aNuc = (u8) dna_toupper(a[ix]);
			bNuc = (u8) dna_toupper(b[ix]);
			if (aNuc != bNuc) { isMatch = false;  break; }
			}
		if (isMatch) return partIx;
		}

	return -1; // (no matching partition was found)
	}

//----------
//
// score_identical_partition--
//	Compute the score of two partitions, which are assumed to have indentical
//	length.
//
//----------
//
// Arguments:
//	seq*		seq1:		The sequence containing p1.
//	seq*		seq2:		The sequence containing p2.
//	partition*	p1:			One partition.
//	partition*	p2:			The other partition.
//	scoreset*	scoring:	The scoring scheme to use.
//
// Returns:
//	the score.
//
//----------
//
// Notes:
//
// (1)	We assume, WITHOUT CHECKING, that the partitions have the same length.
//
// (2)	(see note 1 in identical_sequences, regarding overflow)
//
//----------

static score score_identical_partition
   (seq*			seq1,
	seq*			seq2,
	partition*		p1,
	partition*		p2,
	scoreset*		scoring)
	{
	u8*				a,   *b;
	u8				aNuc, bNuc;
	score			s, sub;
	unspos			len, ix;

	len = p1->sepAfter - (p1->sepBefore+1);

	a = seq1->v + p1->sepBefore+1;
	b = seq2->v + p2->sepBefore+1;
	s = 0;
	for (ix=0 ; ix<len ; ix++)
		{
		aNuc = (u8) dna_toupper(a[ix]);
		bNuc = (u8) dna_toupper(b[ix]);
		if (aNuc != bNuc) return false;

		sub = scoring->sub[aNuc][bNuc];		// (see note above about overflow)
		if (s == bestPossibleScore)
			;
		else if ((sub <= 0) || (s < bestPossibleScore - sub))
			s += sub;
		else
			s =  bestPossibleScore;
		}

	return s;
	}

//----------
//
// score_identical_partition_of--
//	Compute the score of a partition versus a sequence, which are assumed to
//	have indentical length.
//
//----------
//
// Arguments:
//	seq*		seq1:		The sequence containing p1.
//	seq*		seq2:		The other sequence (not partitioned).
//	partition*	p1:			The partition.
//	scoreset*	scoring:	The scoring scheme to use.
//
// Returns:
//	the score.
//
//----------
//
// Notes:
//
// (1)	We assume, WITHOUT CHECKING, that the partition and sequence have the
//		same length.
//
// (2)	(see note 1 in identical_sequences, regarding overflow)
//
//----------

static score score_identical_partition_of
   (seq*			seq1,
	seq*			seq2,
	partition*		p1,
	scoreset*		scoring)
	{
	u8*				a,   *b;
	u8				aNuc, bNuc;
	score			s, sub;
	unspos			len, ix;

	len = p1->sepAfter - (p1->sepBefore+1);

	a = seq1->v + p1->sepBefore+1;
	b = seq2->v;
	s = 0;
	for (ix=0 ; ix<len ; ix++)
		{
		aNuc = (u8) dna_toupper(a[ix]);
		bNuc = (u8) dna_toupper(b[ix]);
		if (aNuc != bNuc) return false;

		sub = scoring->sub[aNuc][bNuc];		// (see note above about overflow)
		if (s == bestPossibleScore)
			;
		else if ((sub <= 0) || (s < bestPossibleScore - sub))
			s += sub;
		else
			s =  bestPossibleScore;
		}

	return s;
	}

//----------
//
// new_traceback--
//	Allocate some traceback data.
//
//----------
//
// Arguments:
//	u32		size:	The maximum number of bytes to allocate.
//
// Returns:
//	A pointer to a newly allocated traceback data;  failures result in program
//	fatality.  The caller must eventually dispose of the table, with a call to
//	free_traceback().
//
//----------

// ~~~ github issue 52 ~~~ 
// The formula here to compute the number of cells is subject to integer
// overflow if size>INT_MAX.

tback* new_traceback
   (u32		size)
	{
	tback*	tb;
	int		cells;

	// sanity check

	if (size < sizeof(tback))
		suicidef ("in new_traceback(), size can't be %u", size);

	// allocate

	cells = 1 + (size - sizeof(tback)) / sizeof(tb->space[0]);
	tb = (tback*) malloc_or_die ("new_traceback", size);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
	if (size >= (2u << 20))
		(void) madvise (tb, size, MADV_HUGEPAGE);
#endif

	// initialize

	tb->size = cells;

	return tb;
	}

//----------
//
// free_traceback--
//	Deallocate traceback data.
//
//----------
//
// Arguments:
//	tback*	tb:	The traceback data to dispose of.
//
// Returns:
//	(nothing)
//
//----------

void free_traceback
   (tback*	tb)
	{
	free_if_valid ("free_traceback", tb);
	}

//----------
//
// ydrop_align--
//	The Y-drop variant of dynamic programming is applied to create a gapped
//	alignment by extending in both directions from an "anchor point".
//
//----------
//
// Arguments:
//	alignio*	io:		The collection of input arguments, and a place to store
//						.. results.  The input arguments describe the alignment
//						.. problem to be solved.  See the definition of the type
//						.. alignio for more details.
//
// Returns:
//  nothing;  actual result values are in io: s, start1, start2, stop1, stop2
//	and script.
//
//----------
//
// Notes:
//
// (1)	(see github issue 54) The alignment problem is split into a left and
//		right part, at the anchor point. The fact that the anchor point goes
//		into one part but not the other means that two runs may give
//		different results when everything is the same but in one run the
//		target is reversed. It is presumed that this is rare, but it has not
//		been measured.
//
//		The split occurs in this code:
//		  scoreLeft  = ydrop_one_sided_align(...)
//		   ...
//		  scoreRight = ydrop_one_sided_align(...)
//
//		When the target is reversed, this effectively moved the anchor point
//		into the other half of the alignment. In the issue 54 example, this
//		cause a 2-base indel that had been at the start of one half to be
//		two 1-base indels, one at the start of each half. This in turn caused
//		the indels to be avoided in favor of a poorer overall alignment with
//		more mismatches.
//
//		Possible solutions:
//		(1a) Include the anchor point in both halves, then try to sort things
//		out when merging the two alignments. Seems like a writhing sack of
//		worms to guarantee, and still could have similar cases of strand
//		differences.
//		(1b) Compute the score of the windows on both sides of the anchor
//		(these are already computed in segment_peak) and use whichever of those
//		two is higher to decide which half the anchor should go in. This is
//		relatively easy to implement, but it's hard to know which side is the
//		'right' one, there's no guarantee that the one chosen will give the
//		better alignment score, and there will still be cases where strand
//		differences could occur (e.g. if those two secondary windows have the
//		same score.
//
//		At present (Feb/2023) the best thing to do is nothing -- just leave it
//		as is.
//
//----------

static void lop_initial_indels (alignio* io);
static void lop_final_indels   (alignio* io);


#ifndef snoopSubprobs
#define snoopSubprobsA_V ;
#define snoopSubprobsA_1 ;
#define snoopSubprobsA_2 ;
#define snoopSubprobsA_3 ;
#endif // not snoopSubprobs

#ifdef snoopSubprobs

#define snoopSubprobsA_V                                                     \
	partition*	part;                                                        \
	char*		name1, *name2

#define snoopSubprobsA_1                                                     \
	if (snoopSubprobsSeq1->partition.p == NULL)                              \
		{                                                                    \
		name1 = (snoopSubprobsSeq1->useFullNames)? snoopSubprobsSeq1->header \
		                                         : snoopSubprobsSeq1->shortHeader; \
		if ((name1 == NULL) || (name1[0] == 0)) name1 = "seq1";              \
		}                                                                    \
	else                                                                     \
		{                                                                    \
		part  = lookup_partition (snoopSubprobsSeq1, anchor1);               \
		name1 = &snoopSubprobsSeq1->partition.pool[part->header];            \
		}                                                                    \
                                                                             \
	if (snoopSubprobsSeq2->partition.p == NULL)                              \
		{                                                                    \
		name2 = (snoopSubprobsSeq2->useFullNames)? snoopSubprobsSeq2->header \
		                                         : snoopSubprobsSeq2->shortHeader; \
		if ((name2 == NULL) || (name2[0] == 0)) name2 = "seq2";              \
		}                                                                    \
	else                                                                     \
		{                                                                    \
		part  = lookup_partition (snoopSubprobsSeq2, anchor2);               \
		name2 = &snoopSubprobsSeq2->partition.pool[part->header];            \
		}                                                                    \
                                                                             \
	fprintf (stderr, "align:\tbck\t%s\t" unsposFmt "\t" unsposFmt            \
	                         "\t%s\t" unsposFmt "\t" unsposFmt,              \
	                 name1, io->len1-anchor1-2, (anchor1+1)-io->low1,        \
	                 name2, io->len2-anchor2-2, (anchor2+1)-io->low2);

#define snoopSubprobsA_2                                                     \
	if (snoopSubprobsSeq1->partition.p == NULL)                              \
		{                                                                    \
		name1 = (snoopSubprobsSeq1->useFullNames)? snoopSubprobsSeq1->header \
		                                         : snoopSubprobsSeq1->shortHeader; \
		if ((name1 == NULL) || (name1[0] == 0)) name1 = "seq1";              \
		}                                                                    \
	else                                                                     \
		{                                                                    \
		part  = lookup_partition (snoopSubprobsSeq1, anchor1);               \
		name1 = &snoopSubprobsSeq1->partition.pool[part->header];            \
		}                                                                    \
                                                                             \
	if (snoopSubprobsSeq2->partition.p == NULL)                              \
		{                                                                    \
		name2 = (snoopSubprobsSeq2->useFullNames)? snoopSubprobsSeq2->header \
		                                         : snoopSubprobsSeq2->shortHeader; \
		if ((name2 == NULL) || (name2[0] == 0)) name2 = "seq2";              \
		}                                                                    \
	else                                                                     \
		{                                                                    \
		part  = lookup_partition (snoopSubprobsSeq2, anchor2);               \
		name2 = &snoopSubprobsSeq2->partition.pool[part->header];            \
		}                                                                    \
                                                                             \
	fprintf (stderr, "\nalign:\tfwd\t%s\t" unsposFmt "\t" unsposFmt          \
	                           "\t%s\t" unsposFmt "\t" unsposFmt,            \
	                 name1, anchor1, io->high1-(anchor1+1),                  \
	                 name2, anchor2, io->high2-(anchor2+1));

#define snoopSubprobsA_3                                                     \
	fprintf (stderr, "\n");

#endif // snoopSubprobs


static void ydrop_align
   (alignio*	io)
	{
	unspos		anchor1, anchor2;
	unspos		end1, end2;
	score		scoreLeft, scoreRight;
	editscript* script, *scriptRight;
	u32			op;
#ifdef snoopAlgorithm
	int			snoop = true;
#endif // snoopAlgorithm
	snoopSubprobsA_V;

	if (io == NULL)
		suicide ("ydrop_align() called with NULL pointer.");

#ifdef snoopAlignioInput
	dump_alignio_input (stderr, io);
#endif // snoopAlignioInput

	gapped_extend_count_stat (numAnchorsExtended);

	anchor1 = io->anchor1;
	anchor2 = io->anchor2;

#ifdef snoopAlgorithm
#if ((defined debugPosA1) && (defined debugPosB1))
	snoop = ((anchor1 == debugPosA1) && (anchor2 == debugPosA2))
	     || ((anchor1 == debugPosB1) && (anchor2 == debugPosB2));
#elif (defined debugPosA1)
	snoop = (anchor1 == debugPosA1) && (anchor2 == debugPosA2);
#elif (defined debugPosB1)
	snoop = (anchor1 == debugPosB1) && (anchor2 == debugPosB2);
#endif // debugPosA1,debugPosB1
#endif // snoopAlgorithm

#ifdef snoopAlgorithm
	if (snoop)
		{
		fprintf (stderr, "gapE  = " scoreFmtSimple "\n", io->scoring->gapExtend);
		fprintf (stderr, "gapOE = " scoreFmtSimple "\n", io->scoring->gapOpen + io->scoring->gapExtend);
		fprintf (stderr, "yDrop = " scoreFmtSimple "\n", io->yDrop);
		dump_score_set (stderr, io->scoring, (u8*)"ACGTacgtNn", (u8*)"ACGTacgtNn");
		}
#endif // snoopAlgorithm

	// nota bene: the left/right split here is not robust to separate runs
	// in which the target is reversed; see github issue 54 and note (1) above

	snoopSubprobsA_1;

	script = edit_script_new();
	dbg_timing_gapped_extend_sub (debugClockYdropOneSidedAlign);
	scoreLeft = ydrop_one_sided_align (io, /*reverse*/ true,
	                                   io->rev1 + io->len1 - anchor1 - 2,
	                                   io->rev2 + io->len2 - anchor2 - 2,
	                                   (anchor1+1) - io->low1,
	                                   (anchor2+1) - io->low2,
	                                   io->trimToPeak,
	                                   &script, &end1, &end2);
	dbg_timing_gapped_extend_add (debugClockYdropOneSidedAlign);
	io->start1 = anchor1 + 1 - end1;
	io->start2 = anchor2 + 1 - end2;

	snoopSubprobsA_2;

	scriptRight = reset_tls_edit_script(&tls_es_right);
	dbg_timing_gapped_extend_sub (debugClockYdropOneSidedAlign);
	scoreRight = ydrop_one_sided_align (io, /*reverse*/ false,
	                                    io->seq1 + anchor1,
	                                    io->seq2 + anchor2,
	                                    io->high1 - (anchor1+1),
	                                    io->high2 - (anchor2+1),
	                                    io->trimToPeak,
	                                    &scriptRight, &end1, &end2);
	tls_es_right = scriptRight;
	dbg_timing_gapped_extend_add (debugClockYdropOneSidedAlign);
	io->stop1 = anchor1 + end1;
	io->stop2 = anchor2 + end2;

	snoopSubprobsA_3;

#ifdef snoopAlgorithm
	if (snoop)
		{
		fprintf          (stderr, "==== left edit script:\n");
		dump_edit_script (stderr, script);
		fprintf          (stderr, "==== right edit script:\n");
		dump_edit_script (stderr, scriptRight);
		}
#endif // snoopAlgorithm

	edit_script_reverse (scriptRight);
	edit_script_append  (&script, scriptRight);

	io->s      = scoreRight + scoreLeft;
	io->script = script;

#ifdef snoopAlgorithm
	if (snoop)
		{
		fprintf          (stderr, "==== combined edit script:\n");
		dump_edit_script (stderr, script);
		fprintf          (stderr, "\n");
		}
#endif // snoopAlgorithm

	// in rare cases, the DP algorithm can produce an alignment that starts or
	// ends with a gap;  remove those here

	if (io->script->len != 0)
		{
		op = edit_op_operation (io->script->op[0]);
		if (op != editopSub)
			lop_initial_indels (io);
			// nota bene: lop_initial_indels will not set len to zero

		op = edit_op_operation (io->script->op[io->script->len-1]);
		if (op != editopSub)
			lop_final_indels (io);
		}

#if ((defined(snoopAlignioOutput)) || (defined(snoopEditScripts)))
	dump_alignio_output (stderr, io);
#endif // snoopAlignioOutput OR snoopEditScripts
	}


// lop_initial_indels--

static void lop_initial_indels
   (alignio*	io)
	{
	unspos		pos1, pos2;
	u32      	opIx, op, rpt, numIndelOps;

	// scan past all indel ops at the start

	pos1 = io->start1;
	pos2 = io->start2;

	for (opIx=0 ; opIx<io->script->len ; opIx++)
		{
		op  = edit_op_operation (io->script->op[opIx]);
		rpt = edit_op_repeat    (io->script->op[opIx]);
		if      (op == editopSub) break;
		else if (op == editopIns) pos2 += rpt;
		else if (op == editopDel) pos1 += rpt;
		}

	numIndelOps = opIx;

	// special case if the alignment was nothing but indels;  assign it a
	// phenominally bad score so that something downstream from us will discard
	// it

	if (numIndelOps == io->script->len)
		{
		io->s = worstPossibleScore;
		return;
		}

	// modify the starting position, copy the remainder of the edit script
	// forward, and rescore the alignment

	io->start1 = pos1;
	io->start2 = pos2;

	io->script->len -= numIndelOps;
	for (opIx=0 ; opIx<io->script->len ; opIx++)
		io->script->op[opIx] = io->script->op[opIx+numIndelOps];

	io->s = score_alignment (io->scoring,
	                         io->seq1, io->start1,
	                         io->seq2, io->start2,
	                         io->script);
	}


// lop_final_indels--

static void lop_final_indels
   (alignio*	io)
	{
	unspos		pos1, pos2;
	u32      	opIx, op, rpt;

	// scan past all indel ops at the end

	pos1 = io->stop1;
	pos2 = io->stop2;

	for (opIx=io->script->len ; opIx>0 ; )
		{
		opIx--;
		op  = edit_op_operation (io->script->op[opIx]);
		rpt = edit_op_repeat    (io->script->op[opIx]);
		if      (op == editopSub) { opIx++;  break; }
		else if (op == editopIns) pos2 -= rpt;
		else if (op == editopDel) pos1 -= rpt;
		}

	// special case if the alignment was nothing but indels;  assign it a
	// phenominally bad score so that something downstream from us will discard
	// it

	if (opIx == 0)
		{
		io->s = worstPossibleScore;
		return;
		}

	// modify the ending position, truncate the edit script, and rescore the
	// alignment

	io->stop1 = pos1;
	io->stop2 = pos2;

	io->script->len = opIx;

	io->s = score_alignment (io->scoring,
	                         io->seq1, io->start1,
	                         io->seq2, io->start2,
	                         io->script);
	}

//----------
//
// ydrop_one_sided_align--
//	Find an gapped alignment in one direction from a starting point.
//
//----------
//
// Arguments:
//	alignio*	io:			Other input arguments for the alignment problem
//							.. being solved.  Of interest to this routine are
//							.. the scoring parameters (scoring and yDrop) and
//							.. the rightSeg/leftSeg stuff, which is used to
//							.. track sweep row bounds caused by previous
//							.. alignments.
//	int			reversed:	true  => search to the lower-left
//							false => search to the upper-right
//	u8*			A:			Query sequence (conceptually vertical)
//							.. (indexed by 1..M, see note below)
//	u8*			B:			Subject sequence (conceptually horizontal)
//							.. (indexed by 1..N, see note below)
//	unspos		M:			Length of query sequence.
//	unspos		N:			Length of subject sequence.
//	int			trimToPeak:	true  => always trim end of alignment to score peak.
//							false => don't trim if extension runs into end of
//							         .. sequence (see note 12 below).
//	editscript** script:	Place to return the resulting edit script.  Note
//							.. that this is in traceback order, with the
//							.. alignment's starting point corresponding to the
//							.. final operation in the edt script.
//	unspos*		end1:		Place to return the alignment end, in A.
//	unspos*		end2:		Place to return the alignment end, in B.
//
// Returns:
//  The score of the alignment.
//
//----------
//
// Notes:
//	- A and B are indexed starting from 1, so the pointers must point to one
//	  character before the start of the string.  That character is ignored.
//
//	- Whether reversed is true or false, the DP matrix is conceptually scanned
//	  from bottom-up, and from left-to-right (see diagram below).  What changes
//	  is the equivalence between DP row,col and sequence row,col.
//
//			           ------ right ----->
//			      +----+------------------+
//			row M |A[M]|                  |  ^
//			 ...  |... |                  |  |
//			row 1 |A[1]|    DP Matrix     |  up
//			row 0 |    |                  |  |
//			      |    +------------------+  |
//			      |          B[1] ... B[N]|
//			      +-----------------------+
//			            col  col  ...  col
//			             0    1         N
//
//----------
//
// Implementation Notes:
//
// (1)	We manage the external bounds of the current sweep row by keeping track
//		of the alignment and the specific segments that constrain the feasible
//		region on the left (leftAlign,leftSeg) and right (rightAlign,rightSeg),
//		if they exist.  These are initially set to the constraints of the anchor
//		point, and information is maintained to allow efficient updating as the
//		sweep row advances.
//
//		For a given row, the values L and R bracket the legal DP columns to
//		compute.  Neither column L nor R is a valid column in that row, being
//		part of a previous alignment or off the left or right edge of the
//		matrix.  Similarly, LY and RY bracket the intersection of the y-drop
//		feasible region and the left/right bounds.
//
// (2)  The new alignment should not be allowed to intersect any previously
//		found alignments, so we have to keep track of "active segments"-- gap-
//		free segments of earlier alignments that intersect the sweep row within
//		the feasible region.  These are kept in a list that supports insertion
//		and deletion when the sweep row reaches either end of an earlier
//		alignment.
//
//		As we advance the sweep row, update_active_segs identifies all columns
//		(within the feasible range) that intersect an existing alignment.  It
//		marks the corresponding DP cells as 'masked' (the mask indicator value
//		is the current row number, so that we don't have to erase them for the
//		next sweep row).  When the sweep encounters a masked cell, it refuses
//		to step to it, and sets all three scores to -infinity so that no step
//		will be taken from it.
//
// (3)	Memory for traceback cells is provided by the caller (in io->tb).  That
//		memory is carved into pieces matching the computed rows/slices of the DP
//		matrix.  This routine allocates an array of indexes to the start of
//		each row (with the index offset to the left so that columns index the
//		correct cells).
//
//		The memory for this index array is allocated here, and lives across
//		calls as a static variable.  We allocate it in multiples of 512K in the
//		hope that this improves performance on some platforms (specifically, to
//		avoid expensive mmap/munmap activity in linux with gnu malloc);  it is
//		not clear whether this helps.
//
//		We use an array of indexes, rather than an array of pointers, to reduce
//		the memory requirement on 64-bit machines.  Pointers on such machines
//		would require 8 bytes per entry, whereas indexes require only 4 bytes.
//
//		The BLASTZ version of this function allocated a (potentially) very large
//		pointer array.  It allocated at least M+1 entries, one for each possible
//		row.  For long sequences such as human chromosome 1 (~ 250 MB), this
//		required 1GB of memory if the anchor was close to either end of the
//		sequence.  Typical alignments are very unlikely to use that many rows,
//		especially if B is much shorter than A.  So in this implementation, the
//		pointer array is initially allocated as 1% of the the sequence length,
//		but not more than the length of B, and rounded up to a multiple of 512K
//		bytes.  It is "sort of" expanded at a rate of 6% whenever the DP scan
//		requires more rows (in practice, it just allocates the next chunk of
//		512K bytes).  We don't want to have to reallocate very often, because
//		realloc may have to copy the entire contents to the new buffer (even if
//		we don't need it to, as when we are starting a new alignment;  too bad
//		malloc/realloc doesn't provide a routine that lets us say "I need more,
//		but I don't need you to preserve the contents).
//
// (4)	We only use DP memory corresponding to one row/slice of the matrix.  At
//		any time, we need information about cells in one row and the row above
//		it, but we only need both rows at the scan point.  We use three local
//		variables to represent the extra cell there.
//
//		One pointer (dp) scans the cells for the lower row (the row being read),
//		another (dq) scans the upper row.  These pointers are the same when
//		the two rows have the same left bound.  When the upper row has a
//		different bound (which is necessarily further to the right), dq will
//		lag behind dp.
//
// (5)	The inner loop scans the current row from left to the right, starting
//		with column LY and ending before column RY.  Note that column LY is an
//		invalid column (it is column zero, or it is on a segment, or it is
//		beyond ydrop);  this corresponds to the traditional full DP algorithm
//		computing column zero even though column one is the first character of
//		B.
//
//		The following are true for each pass through the inner loop (see note
//		(4) for information about dp and dq):
//
//			We enter the loop each time with
//				dp points to cell to read  DP[*][col]
//				dq points to cell to write DP[*][col]
//				C[row-1][col] in dp->CC
//				C[row  ][col] in c (proposed, not final)
//				D[row  ][col] in dp->DD
//				I[row  ][col] in i
//				A[row  ][*  ] reflected in sub[*]
//				B[col+1]      in *b
//			And during the loop, we will write
//				C[row  ][col  ] to dq->CC, and check/update bestScore
//				C[row  ][col+1] to c (proposed)
//				I[row  ][col+1] to i
//				D[row+1][col  ] to dq->DD
//				link into C[row][col] to *tbp
//
//		It is important to realize that the stored values in one cell are for
//		the C node in one row and the D node for the row above it.
//
// (6)	At the beginning of each row, we grab a pointer (sub) to the row of the
//		substitution scores matrix for the character A[row].  At the end of each
//		pass through the inner loop, we look up the score for the character
//		B[col+1].  Thus we are computing the value of a substitution into
//		node C[row,col+1].
//
// (7)	The trace-back information, i.e., to trace backwards along an optimal
//		path, is packed into one byte per dynamic-programming grid point.  At
//		each grid point there are three nodes: C which is entered by one
//		diagonal edge,  D which is entered by two vertical edges (from a D node
//		and a C node), and I which is entered by two horizontal edges (from an
//		I node and a C node).  See ref [1] for further details.
//
//		The right-most two bits hold cFromC (0), cFromI (1) or cFromD (2),
//		telling how this cell's C node gets the maximum score from an entering
//		edge.
//
//		iExtend (4) and dExtend (8) relate to edges *exiting* this cell to the I
//		or D node in the next column or row, respectively.  iExtend is set iff
//		it is better to take a horizontal edge from this cell's I node (a gap
//		extend) than a horizontal edge from the C node (a gap open).  dExtend
//		has a similar meaning for vertical edges.
//
// (8)	The loop to compute the first row of the DP matrix is limited by col<=N,
//		but instead this ought to be col<R.  However, that might necessitate
//		some code to allow for any overhang on the next row (similar to the code
//		for note (9)).  Further, the other limit, c>=-yDrop, will keep us from
//		going very far (with typical values, this condition will stop us after
//		around 300 columns).
//
// (9)	When we stop computing one row at its right bound, we may still need
//		to prolong computation in the row to support an overhang on the row
//		above.  We do so by allowing a series of insertions.
//
//		The following are true for each pass through the row prolongation loop:
//			dq points to cell to write DP[*][col]
//			I[row][col] in i
//
// (10) We use the loop body below left even though the one below right seems
//		more mathematically correct.
//
//			dq->CC = c;						dq->CC = c;
//			(dq++)->DD = c - gapOE;			c -= gapE;
//			c -= gapE;						(dq++)->DD = c;
//			*(tbp++) = cFromI;				*(tbp++) = cFromI;
//
//		However, using the one on the right caused problems aligning
//
//			A=GTTTTTTTTTTTTTTTCTT
//			B=TTTTTTTTTTTTTTTTTTCTT
//
//		It preferred the alignment on the left to the one on the right, because
//		it failed to charge a second gap open penalty.
//
//			---GTTTTTTTTTTTTTTTCTT			--GTTTTTTTTTTTTTTTCTT
//			TTT-TTTTTTTTTTTTTTTCTT			TTTTTTTTTTTTTTTTTTCTT
//
// (11) Blastz had a potential problem with the feasibility bounds LY and RY.
//		update_LR_bounds occasionally will create the condition RY < LY.  This
//		means that no columns of this dp matrix row will be computed, because
//		the col<RY clause in the column loop will halt the loop, and the post-
//		loop check for LY>=RY will halt the routine.  However, the calculation
//		of tbNeeded is suspect, since it could conceivably be negative.  I don't
//		believe it ever goes negative in practice (because I don't think RY-LY
//		is ever less than -2), but for safety sake we clip it at zero.
//
// (12) Correction for short read "mismatch shadow".  The original intent of
//		this routine is that the two sequences would be long (e.g. chromosomes).
//		In that context, it made sense to trim any negatively-scoring suffix
//		from the end of an alignment.  However, if one of the sequences is a
//		short read (e.g. 50 bases), we are usually interested in aligning the
//		entire read if we can.  If we don't, we will be creating a bias against
//		reporting mismatches near the end of the reads.
//
//		Suppose scores are +1 for a match and -7 for a mismatch.  Then any
//		mismatch within 7 bases of the end will create a negatively-scoring
//		suffix, even if all the bases between it and the end are matches.  If
//		this is trimmed, that mismatch is never reported as part of an
//		alignment.
//
//		The argument trimToPeak is added to control this behavior.  If
//		trimToPeak is true, we *always* trim the alignment end back to the
//		maximum scoring location.  If trimToPeak is false, we don't trim if we
//		happen to encounter the end of the sequence.
//
// (13) The BLASTZ loop to compute the first row of dp matrix was equivalent to
//		this:
//
//			dq = dynProg->p;
//			dq->CC = 0;
//			c = (dq++)->DD = -gapOE;
//
//			for (col=1 ; (col<=N)&&(c>=-yDrop) ; col++)
//				{
//				dq->CC = c;
//				(dq++)->DD = c - gapOE;
//				c -= gapE;
//				}
//
//		The (c>=-yDrop) part of this test is not correct, because it is testing
//		the value of the D entry in the cell, instead of the C entry.
//
// (14)	Bounding segment calculations are initially done w.r.t. the full DP
//		matrix with forward orientation of the sequences.  When we are doing a
//		reversed alignment, L and R (the left and right bounds) must be
//		swapped.  This swap appeared to be performed wrong in BLASTZ, and has
//		been changed, as shown in this table:
//			
//			left    right  | BLASTZ  | LASTZ     |
//			bound?  bound? | L'   R' | L'    R'  |
//			---------------+---------+-----------+
//			  no      no   |  L   R  |  L    R   |
//			  no      yes  | -R   R  | -R+1  N+1 |
//			  yes     no   |  L  -L  |  0   -L-1 |
//			  yes     yes  | -R  -L  | -R+1 -L-1 |
//			---------------+---------+-----------+
//
//----------

//=== macros for ydrop_one_sided_align ===

#define cFromC  0		// (c bit is no bits) see note (7)
#define cFromI  1
#define cFromD  2
#define iExtend 4
#define dExtend 8
#define cidBits (cFromC | cFromI | cFromD)

#define op_string(op) ((op==cFromC)? "SUB" : (op==cFromI)? "INS" : (op==cFromD)? "DEL" : "???")


#define prune                                                                \
	c = dp->CC + sub[*(b++)];         /* propose C[row][col+1]         */    \
	if (col == LY)                    /* (we're at first col in sweep) */    \
		LY++;                                                                \
	else                                                                     \
		{                             /* 'set' I[row][col+1]           */    \
		i = dq->DD = dq->CC = negInf; /* .. and set D[row+1][col]      */    \
		dq++;                         /* .. and set C[row+1][col]      */    \
		}                                                                    \
	dp++;                                                                    \
	*(tbp++) = 0;


//=== stuff for link_to_string ===

#define include_link_to_string                                               \
static char* link_to_string (int link)                                       \
	{                                                                        \
	static char  str[100];                                                   \
	char* s = str;                                                           \
	*(s++) = '{';                                                            \
	if ((link & cidBits) == 0) { *(s++) = 'c';  *(s++) = ','; }              \
	if ((link & cFromI)  != 0) { *(s++) = 'i';  *(s++) = ','; }              \
	if ((link & cFromD)  != 0) { *(s++) = 'd';  *(s++) = ','; }              \
	if ((link & iExtend) != 0) { *(s++) = 'i';  *(s++) = 'i';  *(s++) = ','; } \
	if ((link & dExtend) != 0) { *(s++) = 'd';  *(s++) = 'd';  *(s++) = ','; } \
	if (s > str+1) s--;                                                      \
	*(s++) = '}';                                                            \
	*s = 0;                                                                  \
	return str;                                                              \
	}


//=== stuff for snoopAlgorithm ===

#ifndef snoopAlgorithm
#define snoopAlgorithm_1    ;
#define snoopAlgorithm_2    ;
#define snoopAlgorithm_3    ;
#define snoopAlgorithm_4A   ;
#define snoopAlgorithm_4B   ;
#define snoopAlgorithm_4C   ;
#define snoopAlgorithm_5    ;
#define snoopAlgorithm_5A   ;
#define snoopAlgorithm_5B   ;
#define snoopAlgorithm_6    ;
#define snoopAlgorithm_7A   ;
#define snoopAlgorithm_7B   ;
#define snoopAlgorithm_7C   ;
#define snoopAlgorithm_7D   ;
#define snoopAlgorithm_7E   ;
#define snoopAlgorithm_8    ;
#endif // not snoopAlgorithm

#ifdef snoopAlgorithm

static char ccSnoop[100];
static char ddSnoop[100];
static char iiSnoop[100];

static char* relative_to_infinity (score s)
	{
	static char  str[100];
	if      (s <  negInf)      sprintf (str, "-inf"  scoreFmtSimple, s-negInf);
	else if (s == negInf)      sprintf (str, "-inf");
	else if (s <= negInf+2000) sprintf (str, "-inf+" scoreFmtSimple, s-negInf);
	else                       sprintf (str,         scoreFmtSimple, s);
	return str;
	}

include_link_to_string

#define snoopAlgorithm_1                                                     \
	if (snoop)                                                               \
		{                                                                    \
		char A25[26], B25[26];                                               \
		                                                                     \
		strncpy (A25, (char*) A+1, sizeof(A25));  A25[sizeof(A25)-1] = 0;    \
		strncpy (B25, (char*) B+1, sizeof(B25));  B25[sizeof(B25)-1] = 0;    \
		                                                                     \
		fprintf (stderr, "\nydrop_one_sided_align(" unsposSlashFmt ") %s"    \
						 "  A=%s (" unsposFmt ")"                            \
						 "  B=%s (" unsposFmt ")\n",                         \
						 io->anchor1, io->anchor2,                           \
						 (reversed)?" reversed":"forward",                   \
						 A25, M, B25, N);                                    \
		}

#define snoopAlgorithm_2                                                     \
	if (snoop)                                                               \
		{                                                                    \
		strcpy (ccSnoop, relative_to_infinity ((dq-1)->CC));                 \
		strcpy (ddSnoop, relative_to_infinity ((dq-1)->DD));                 \
		fprintf (stderr,"init edge, dynProg=%08lX dpLen=%08X\n",             \
					 (long) dynProg, dynProg->len);                          \
		fprintf (stderr, "\n[%3u,%3u]"                                       \
						 "  [%d].cc=%s  [%d].DD=%s"                          \
						 "  dq=%d\n",                                        \
						 0, 0, 0, ccSnoop, 0, ddSnoop, 0);                   \
		}

#define snoopAlgorithm_3                                                     \
	if (snoop)                                                               \
		{                                                                    \
		strcpy (ccSnoop, relative_to_infinity ((dq-1)->CC));                 \
		strcpy (ddSnoop, relative_to_infinity ((dq-1)->DD));                 \
		fprintf (stderr, "[%3u,%3u]"                                         \
						 "  [" unsposFmt "].cc=%s"                           \
						 "  [" unsposFmt "].DD=%s"                           \
						 "  dq=%d\n",                                        \
						 0, col, col, ccSnoop, col, ddSnoop, col);           \
		}

#define snoopAlgorithm_4A                                                    \
	if (snoop)                                                               \
		fprintf (stderr, "\nrow " unsposFmt                                  \
		                 "  LY=" unsposFmt                                   \
		                 " RY=" unsposFmt,                                   \
		                 row, LY, RY);

#define snoopAlgorithm_4B                                                    \
	if (snoop)                                                               \
		fprintf (stderr, " ->  L=" sgnposFmt                                 \
		                 " R=" sgnposFmt                                     \
		                 "  LY=" unsposFmt                                   \
		                 " RY=" unsposFmt,                                   \
		                 L, R, LY, RY);

#define snoopAlgorithm_4C                                                    \
	if (snoop)                                                               \
		fprintf (stderr, "  tbNeeded=%d  dp=%ld  dq=%ld\n",                  \
		                 tbNeeded, (long) (dp-dynProg->p), (long) (dq-dynProg->p));

#define snoopAlgorithm_5                                                     \
	if (snoop)                                                               \
		{                                                                    \
		strcpy (ccSnoop, relative_to_infinity (c));                          \
		strcpy (ddSnoop, relative_to_infinity (dp->DD));                     \
		strcpy (iiSnoop, relative_to_infinity (i));                          \
		fprintf (stderr, "[%3u,%3u]  %c%c  B[%ld]=%c"                        \
						 "  c=%s  d=%s  i=%s"                                \
						 "  dp=%ld  dq=%ld",                                 \
						 row, col, A[row], B[col], (long) (b-B), *b,         \
						 ccSnoop, ddSnoop, iiSnoop,                          \
						 (long) (dp-dynProg->p), (long) (dq-dynProg->p));    \
		}

#define snoopAlgorithm_5A                                                    \
	if (snoop)                                                               \
		{                                                                    \
		strcpy (ccSnoop, relative_to_infinity (bestScore));                  \
		fprintf (stderr, " **new best score %s**", ccSnoop);                 \
		}

#define snoopAlgorithm_5B                                                    \
	if (snoop)                                                               \
		fprintf (stderr, "\n");

#define snoopAlgorithm_6                                                     \
	if (snoop)                                                               \
		{                                                                    \
		strcpy (ccSnoop, relative_to_infinity ((dq-1)->CC));                 \
		strcpy (ddSnoop, relative_to_infinity ((dq-1)->DD));                 \
		fprintf (stderr, " [%lu].CC=%s [%lu].DD=%s link=%s\n",               \
						 (long) ((dq-1)-dynProg->p), ccSnoop,                \
						 (long) ((dq-1)-dynProg->p), ddSnoop,                \
						 link_to_string (link));                             \
		}

#define snoopAlgorithm_7A                                                    \
	if (snoop)                                                               \
		{                                                                    \
		if ((rightSeg != NULL) && (R > 0))                                   \
			fprintf (stderr, "NN <- " sgnposFmt " (from R)\n", R-1);         \
		else                                                                 \
			fprintf (stderr, "NN <- " sgnposFmt " (from N)\n", (sgnpos)N);   \
		}

#define snoopAlgorithm_7B                                                    \
	if (snoop)                                                               \
		fprintf (stderr, "RY <- " unsposFmt                                  \
		                 " (hit ydrop prior to RY)\n",                       \
		                 RY);

#define snoopAlgorithm_7C                                                    \
	if (snoop)                                                               \
		prevRY = RY;

#define snoopAlgorithm_7D                                                    \
	if ((snoop) && (RY != prevRY))                                           \
		fprintf (stderr, "RY <- " unsposFmt                                  \
		                 " (feasible overhang)\n",                           \
		                 RY);

#define snoopAlgorithm_7E                                                    \
	if (snoop)                                                               \
		fprintf (stderr, "RY <- " unsposFmt                                  \
		                 " (room at right boundary)\n",                      \
		                 RY);

#define snoopAlgorithm_8                                                     \
	if (snoop)                                                               \
		fprintf (stderr, "alignment ends at [%3u,%3u]\n", *_end1, *_end2);

#endif // snoopAlgorithm

#ifdef snoopAlgorithmTrap
static unspos trapRow = 497;
static unspos trapCol = (unspos) -1;
#endif // snoopAlgorithmTrap


//=== stuff for snoopTraceback ===

#ifndef snoopTraceback
#define snoopTraceback_1    ;
#define snoopTraceback_2    ;
#define snoopTraceback_3    ;
#endif // not snoopTraceback

#ifdef snoopTraceback

#define snoopTraceback_1                                                     \
	fprintf (stderr, "(tbp=%08X) tb[%3d,%3d] <- %-2d %-9s\n",                \
					 (u32) tbp-1,                                            \
					 row, col, link, link_to_string(link));

#define snoopTraceback_2                                                     \
	fprintf (stderr, "(tbp=%08X) tb[%3d,%3d] is %-2d %-9s"                   \
	                 " prevOp=%s --> op=%d",                                 \
					 (u32) &tb->space[tbRow[row] + col],                     \
					 row, col, link, link_to_string(link),                   \
					 op_string(prevOp), op);

#define snoopTraceback_3                                                     \
	fprintf (stderr, " -> %s -> row %d, col %d\n",                           \
					 op_string(op), row, col);

#ifndef snoopAlgorithm
include_link_to_string
#endif //snoopAlgorithm

#endif // snoopTraceback


//=== stuff for snoopSubprobs ===

#ifndef snoopSubprobs
#define snoopSubprobsB_1 ;
#define snoopSubprobsB_2 ;
#define snoopSubprobsB_3 ;
#endif // not snoopSubprobs

#ifdef snoopSubprobs

#define snoopSubprobsB_1                                                     \
	if (leftSeg == NULL)                                                     \
		fprintf (stderr, "\n    leftSeg=(none)");                            \
	else                                                                     \
		fprintf (stderr, "\n    leftSeg=%s"                                  \
		                 " " unsposSlashFmt                                  \
		                 " " unsposSlashFmt,                                 \
		                   (leftSeg->type==diagSeg)? "diag"                  \
		                 : (leftSeg->type==horzSeg)? "horz"                  \
		                 : (leftSeg->type==vertSeg)? "vert"                  \
		                                           : "????",                 \
		                 leftSeg->b1, leftSeg->b2,                           \
		                 leftSeg->e1, leftSeg->e2);                          \
	if (rightSeg == NULL)                                                    \
		fprintf (stderr, "\n    rightSeg=(none)");                           \
	else                                                                     \
		fprintf (stderr, "\n    rightSeg=%s"                                 \
		                 " " unsposSlashFmt                                  \
		                 " " unsposSlashFmt,                                 \
		                   (rightSeg->type==diagSeg)? "diag"                 \
		                 : (rightSeg->type==horzSeg)? "horz"                 \
		                 : (rightSeg->type==vertSeg)? "vert"                 \
		                                           : "????",                 \
		                 rightSeg->b1, rightSeg->b2,                         \
		                 rightSeg->e1, rightSeg->e2);                        \
	if (!reversed)                                                           \
		fprintf (stderr, "\n    L=" sgnposFmt " R=" sgnposFmt,               \
		                 L, R);                                              \
	else                                                                     \
		{                                                                    \
		sgnpos tempL = L;                                                    \
		sgnpos tempR = R;                                                    \
		sgnpos tempT = 0;                                                    \
		if      ((leftSeg == NULL) && (rightSeg != NULL)) {                tempL = -R+1;  tempR = N+1;   } \
		else if ((leftSeg != NULL) && (rightSeg == NULL)) { tempR = -L-1;  tempL = 0;                    } \
		else if ((leftSeg != NULL) && (rightSeg != NULL)) { tempT = -L-1;  tempL = -R+1;  tempR = tempT; } \
		fprintf (stderr, "\n    L=" sgnposFmt " R=" sgnposFmt               \
		                   " -> L=" sgnposFmt " R=" sgnposFmt,               \
		                 L, R, tempL, tempR);                                \
		}                                                                    \
	fprintf (stderr, "\n    ----");

#define snoopSubprobsB_2                                                     \
	fprintf (stderr, "\n    row " unsposFmt                                  \
					 " ->  L=" sgnposFmt                                     \
					 " R=" sgnposFmt                                         \
					 "  LY=" unsposFmt                                       \
					 " RY=" unsposFmt,                                       \
					 row, L, R, LY, RY);

#ifndef collect_stats
#define snoopSubprobsB_3                                                     \
	fprintf (stderr, "\n");                                                  \
	fprintf (stderr, "\trows=" unsposFmt, row);
#endif // not collect_stats

#ifdef collect_stats
#define snoopSubprobsB_3                                                     \
	fprintf (stderr, "\n");                                                  \
	fprintf (stderr, "\trows=" unsposFmt, row);                              \
	fprintf (stderr, "\tmaxDpRows=%s", commatize(gappedExtendStats.maxDpRows));
#endif // collect_stats

#endif // snoopSubprobs


//=== stuff for snoopBounds ===

#ifndef snoopBounds
#define debugSnoopBounds_1 ;
#define debugSnoopBounds_2 ;
#define debugSnoopBounds_3 ;
#endif // not snoopBounds

#ifdef snoopBounds

static char* segmentTypeName[3] = {"diag", "horz", "vert"};

#define debugSnoopBounds_1                                                   \
	{                                                                        \
	fprintf (stderr, "bounds: leftSeg(%s)=(" unsposFmt ")/" unsposFmt        \
	                 " anchor=(" unsposFmt ")/" unsposFmt "\n",              \
	                 segmentTypeName[(u8)leftSeg->type],                     \
	                 leftSeg->b1, leftSeg->b2,                               \
	                 anchor1, anchor2);                                      \
	if (leftSeg->type == diagSeg)                                            \
		fprintf (stderr, "bounds: L=(" unsposFmt "-" unsposFmt ")"           \
		                 "-(" unsposFmt "-" unsposFmt ")"                    \
		                 "=" sgnposFmt "\n",                                 \
		                 leftSeg->b2, anchor2, leftSeg->b1, anchor1, L);     \
	else                                                                     \
		fprintf (stderr, "bounds: L=(" unsposFmt "-" unsposFmt ")"           \
		                 "=" sgnposFmt "\n",                                 \
		                 leftSeg->b2, anchor2, L);                           \
	}

#define debugSnoopBounds_2                                                   \
	{                                                                        \
	fprintf (stderr, "bounds: rightSeg(%s)=(" unsposFmt ")/" unsposFmt       \
	                 " anchor=(" unsposFmt ")/" unsposFmt "\n",              \
	                 segmentTypeName[(u8)rightSeg->type],                    \
	                 rightSeg->b1, rightSeg->b2,                             \
	                 anchor1, anchor2);                                      \
	if (rightSeg->type == diagSeg)                                           \
		fprintf (stderr, "bounds: R=(" unsposFmt "-" unsposFmt ")"           \
		                 "-(" unsposFmt "-" unsposFmt ")"                    \
		                 "=" sgnposFmt "\n",                                 \
		                 rightSeg->b2, anchor2, rightSeg->b1, anchor1, R);   \
	else                                                                     \
		fprintf (stderr, "bounds: R=(" unsposFmt "-" unsposFmt ")"           \
		                 "=" sgnposFmt "\n",                                 \
		                 rightSeg->b2, anchor2, R);                          \
	}

#define debugSnoopBounds_3                                                   \
	fprintf (stderr, "bounds: swapped to L=" sgnposFmt " R=" sgnposFmt "\n", \
	                 L, R);

#endif // snoopBounds


//=== traceback row memory (see note (3)) ===
//
// minTbRowsNeeded is the inverse of the round_up result in tbrow_needed

#define minTbRowsNeeded (((((512*1024)/sizeof(u32))-1)*16)/17)

static _Thread_local u32* tbRow = NULL;
static _Thread_local u32  tbRowLen = 0;

static void tbrow_needed (u32 rowsNeeded);
static void tbrow_needed (u32 rowsNeeded)
	{
	u32 needed;
	if (rowsNeeded <= tbRowLen) return;
	needed = round_up(sizeof(u32)*(rowsNeeded+1+rowsNeeded/16), 512*1024);
	tbRow = realloc_or_die ("ydrop_one_sided_align tbRow", tbRow, needed);
	tbRowLen = needed / sizeof(u32);
	}

void free_traceback_rows (void)
	{
	free_if_valid ("free_traceback_rows", tbRow);
	tbRow = NULL;
	tbRowLen = 0;
	}

#define NEG_INF_16 ((int16_t)(-32768))
#define BIAS_16    ((uint32_t)(32768))

typedef struct {
	int16_t* cc0;
	int16_t* dd0;
	int16_t* cc1;
	int16_t* dd1;
	u32*     mask;
	u32      cap;
	u32      tag32;
} SoaDp16Buf;

typedef struct {
	score*   cc0;
	score*   dd0;
	score*   cc1;
	score*   dd1;
	u32      cap;
} SoaDp32Buf;

static _Thread_local SoaDp16Buf tls_soa16 = { NULL, NULL, NULL, NULL, NULL, 0, 0 };
static _Thread_local SoaDp32Buf tls_soa32 = { NULL, NULL, NULL, NULL, 0 };
static _Thread_local const scoreset* tls_sub32_scoring = NULL;
static _Thread_local score tls_sub32_sig[6] = { 0 };
static _Thread_local int tls_sub32_ok = 0;
static _Thread_local int16_t tls_sub32[256][32] __attribute__((aligned(64)));

static void ensure_sub32_lut(const scoreset* sc) {
	if (__builtin_expect(tls_sub32_scoring == sc &&
	                     tls_sub32_sig[0] == sc->sub['A']['A'] &&
	                     tls_sub32_sig[1] == sc->sub['A']['C'] &&
	                     tls_sub32_sig[2] == sc->sub['C']['G'] &&
	                     tls_sub32_sig[3] == sc->sub['G']['T'] &&
	                     tls_sub32_sig[4] == sc->sub['A']['N'] &&
	                     tls_sub32_sig[5] == sc->sub[0][0], 1)) return;
	int ok = (sc->rowsAreDna && sc->colsAreDna) ? 1 : 0;
	for (int ch = 0; ch < 256; ch++) {
		const score* row = sc->sub[ch];
		score r0 = row[0];
		tls_sub32[ch][0] = (r0 <= -32768) ? NEG_INF_16 : (r0 > 32767 ? 32767 : (int16_t)r0);
		if (r0 > -32768 && (r0 < -10000 || r0 > 1000)) ok = 0;
		for (int k = 1; k <= 26; k++) {
			score su = row['A' + k - 1];
			score sl = row['a' + k - 1];
			if (ch != 0 && su != sl) ok = 0;
			if (su <= -32768) {
				tls_sub32[ch][k] = NEG_INF_16;
			} else {
				if (su < -10000 || su > 1000) ok = 0;
				tls_sub32[ch][k] = (int16_t)su;
			}
		}
		for (int k = 27; k < 32; k++) tls_sub32[ch][k] = tls_sub32[ch][0];
	}
	tls_sub32_ok      = ok;
	tls_sub32_scoring = sc;
	tls_sub32_sig[0]  = sc->sub['A']['A'];
	tls_sub32_sig[1]  = sc->sub['A']['C'];
	tls_sub32_sig[2]  = sc->sub['C']['G'];
	tls_sub32_sig[3]  = sc->sub['G']['T'];
	tls_sub32_sig[4]  = sc->sub['A']['N'];
	tls_sub32_sig[5]  = sc->sub[0][0];
}

static inline void* soa16_alloc64(size_t bytes) {
	void* ptr = NULL;
	if (posix_memalign(&ptr, 64, bytes < 64 ? 64 : bytes) != 0)
		suicide("soa16_alloc64 out of memory");
	return ptr;
}

static void soa16_ensure(SoaDp16Buf* b, u32 needed) {
	u32 want = needed + 128u;
	if (want <= b->cap) return;
	u32 old_cap = b->cap;
	u32 ncap = old_cap ? (want + old_cap / 4u + 1024u) : (want + 2048u);
	ncap = (ncap + 63u) & ~63u;

	int16_t* n_cc0 = (int16_t*)soa16_alloc64((size_t)ncap * sizeof(int16_t));
	int16_t* n_dd0 = (int16_t*)soa16_alloc64((size_t)ncap * sizeof(int16_t));
	int16_t* n_cc1 = (int16_t*)soa16_alloc64((size_t)ncap * sizeof(int16_t));
	int16_t* n_dd1 = (int16_t*)soa16_alloc64((size_t)ncap * sizeof(int16_t));
	u32*     n_msk = (u32*)    soa16_alloc64((size_t)ncap * sizeof(u32));

	if (old_cap > 0) {
		memcpy(n_cc0, b->cc0, (size_t)old_cap * sizeof(int16_t));
		memcpy(n_dd0, b->dd0, (size_t)old_cap * sizeof(int16_t));
		memcpy(n_cc1, b->cc1, (size_t)old_cap * sizeof(int16_t));
		memcpy(n_dd1, b->dd1, (size_t)old_cap * sizeof(int16_t));
		memcpy(n_msk, b->mask, (size_t)old_cap * sizeof(u32));
		free(b->cc0); free(b->dd0); free(b->cc1); free(b->dd1); free(b->mask);
	}
	memset(n_msk + old_cap, 0, (size_t)(ncap - old_cap) * sizeof(u32));
	b->cc0 = n_cc0; b->dd0 = n_dd0;
	b->cc1 = n_cc1; b->dd1 = n_dd1;
	b->mask = n_msk;
	b->cap = ncap;
}

static inline int16_t clamp16(int32_t v) {
	if (v <= -32768) return (int16_t)(-32768);
	return (int16_t)v;
}

static inline uint16_t to_biased_u16(int32_t v) {
	int32_t b = v + 32768;
	return (b <= 0) ? (uint16_t)0 : (uint16_t)b;
}

static inline int32_t from_biased_u16(uint16_t u) {
	return (int32_t)u - 32768;
}

#if defined(__AVX512BW__)
static inline int16_t vec_hmax_i16(__m512i v) {
	__m256i lo = _mm512_castsi512_si256(v);
	__m256i hi = _mm512_extracti64x4_epi64(v, 1);
	__m256i m2 = _mm256_max_epi16(lo, hi);
	__m128i m1 = _mm_max_epi16(_mm256_castsi256_si128(m2), _mm256_extracti128_si256(m2, 1));
	m1 = _mm_max_epi16(m1, _mm_srli_si128(m1, 8));
	m1 = _mm_max_epi16(m1, _mm_srli_si128(m1, 4));
	m1 = _mm_max_epi16(m1, _mm_srli_si128(m1, 2));
	return (int16_t)_mm_extract_epi16(m1, 0);
}
#endif

// Cold out-of-line exact scalar fallback (<0.01% of blocks: active-segment hit OR peak+prune in same block).
// Keeping this out-of-line eliminates cold-path register pressure and stack spills in the AVX-512 loop!
static __attribute__((noinline)) int32_t dp_scalar_block_fallback(
	const int16_t* prevCC, const int16_t* prevDD,
	int16_t* curCC, int16_t* curDD,
	const u32* dpMask, u32 maskTag, int has_active,
	const u8* B, const score* sub, u8* tbp,
	u32 col0, u32 prevLY, u32 count,
	score gapE, score gapOE, score yDrop,
	int32_t baseScore, int32_t* io_bestRel, score* io_bestScore,
	unspos row, unspos* io_end1, unspos* io_end2, int* io_endIsBoundary,
	unspos* io_npCol, int32_t i_cur
) {
	u32 p0 = col0 - prevLY;
	int32_t bestRel = *io_bestRel;
	unspos npCol = *io_npCol;
	int32_t c_sc = clamp16((int32_t)prevCC[p0 - 1] + sub[B[col0]]);
	u8 link;
	for (u32 k = 0; k < count; k++) {
		u32 ck = col0 + k;
		u32 pk = p0 + k;
		int32_t d = (int32_t)prevDD[pk];
		int32_t c = c_sc;
		if (has_active && dpMask[pk] == maskTag) {
			c_sc = clamp16((int32_t)prevCC[pk] + sub[B[ck + 1]]);
			i_cur = (int32_t)NEG_INF_16;
			curDD[k] = curCC[k] = NEG_INF_16;
			tbp[k] = 0;
			continue;
		}
		int32_t thresh = bestRel - yDrop;
		if ((d > c) || (i_cur > c)) {
			if (d >= i_cur) { c = d; link = cFromD | iExtend | dExtend; }
			else            { c = i_cur; link = cFromI | iExtend | dExtend; }
			if (c < thresh) {
				c_sc = clamp16((int32_t)prevCC[pk] + sub[B[ck + 1]]);
				i_cur = (int32_t)NEG_INF_16;
				curDD[k] = curCC[k] = NEG_INF_16;
				tbp[k] = 0;
				continue;
			}
			i_cur = clamp16(i_cur - gapE);
			curDD[k] = clamp16(d - gapE);
		} else {
			if (c < thresh) {
				c_sc = clamp16((int32_t)prevCC[pk] + sub[B[ck + 1]]);
				i_cur = (int32_t)NEG_INF_16;
				curDD[k] = curCC[k] = NEG_INF_16;
				tbp[k] = 0;
				continue;
			}
			if (c >= bestRel) {
				bestRel = c;
				*io_bestScore = baseScore + c;
				*io_end1 = row;
				*io_end2 = ck;
				*io_endIsBoundary = false;
			}
			int32_t cOpen = c - gapOE;
			d = clamp16(d - gapE);
			if (cOpen > d) { curDD[k] = clamp16(cOpen); link = cFromC; }
			else           { curDD[k] = (int16_t)d;     link = cFromC | dExtend; }
			i_cur = clamp16(i_cur - gapE);
			if (cOpen > i_cur) i_cur = clamp16(cOpen);
			else               link |= iExtend;
		}
		npCol = ck;
		curCC[k] = (int16_t)c;
		c_sc = clamp16((int32_t)prevCC[pk] + sub[B[ck + 1]]);
		tbp[k] = link;
	}
	*io_bestRel = bestRel;
	*io_npCol   = npCol;
	return i_cur;
}

static void soa32_ensure(SoaDp16Buf* b16, SoaDp32Buf* b32, u32 needed) {
	u32 want = needed + 128u;
	if (want > b16->cap) soa16_ensure(b16, needed);
	if (want <= b32->cap) return;
	u32 old_cap = b32->cap;
	u32 ncap = old_cap ? (want + old_cap / 4u + 1024u) : (want + 2048u);
	ncap = (ncap + 63u) & ~63u;

	score* n_cc0 = (score*)soa16_alloc64((size_t)ncap * sizeof(score));
	score* n_dd0 = (score*)soa16_alloc64((size_t)ncap * sizeof(score));
	score* n_cc1 = (score*)soa16_alloc64((size_t)ncap * sizeof(score));
	score* n_dd1 = (score*)soa16_alloc64((size_t)ncap * sizeof(score));

	if (old_cap > 0) {
		memcpy(n_cc0, b32->cc0, (size_t)old_cap * sizeof(score));
		memcpy(n_dd0, b32->dd0, (size_t)old_cap * sizeof(score));
		memcpy(n_cc1, b32->cc1, (size_t)old_cap * sizeof(score));
		memcpy(n_dd1, b32->dd1, (size_t)old_cap * sizeof(score));
		free(b32->cc0); free(b32->dd0); free(b32->cc1); free(b32->dd1);
	}
	b32->cc0 = n_cc0; b32->dd0 = n_dd0;
	b32->cc1 = n_cc1; b32->dd1 = n_dd1;
	b32->cap = ncap;
}

// Universal 32-bit exact scalar fallback for extreme scores, !trimToPeak (--noytrim), quantum DNA, or case-sensitive gapped matrices
static __attribute__((noinline)) score ydrop_one_sided_align_scalar32
   (alignio*	io,
	int			reversed,
	u8*			A,
	u8*			B,
	unspos		M,
	unspos		N,
	int			trimToPeak,
	editscript** script,
	unspos*		_end1,
	unspos*		_end2)
	{
	tback*		tb     = io->tb;
	int			tbLen  = tb->size;
	scorerow*	allSub = io->scoring->sub;
	score		gapE   = io->scoring->gapExtend;
	score		gapOE  = io->scoring->gapOpen + gapE;
	score		yDrop  = io->yDrop;
	int			yDropTail;
	unspos		anchor1 = io->anchor1, anchor2 = io->anchor2;
	sgnpos		L = 0, R = N + 1, NN;
	unspos		LY, RY, prevLY, row, col = 0, npCol, end1 = 0, end2 = 0;
	int			endIsBoundary = false, tbNeeded;
	score		bestScore = 0, boundaryScore = negInf;
	activeseg*	active = NULL;
	galign*		rightAlign = io->rightAlign, *leftAlign = io->leftAlign;
	galign*		alignList = (!reversed) ? io->aboveList : io->belowList;
	aliseg*		rightSeg = io->rightSeg, *leftSeg = io->leftSeg;
	u8*			tbp;
	u8			link = 0, op, prevOp;

	if (gapE != 0)
		yDropTail = (yDrop / gapE) + 6;
	else {
		int maxYDropTail = 500 * 1000;
		yDropTail = (N < (unsigned int)maxYDropTail) ? (int)(N + 1) : maxYDropTail;
	}

	if (leftSeg != NULL) {
		L = signed_difference(leftSeg->b2, anchor2);
		if (leftSeg->type == diagSeg) L -= signed_difference(leftSeg->b1, anchor1);
	}
	if (rightSeg != NULL) {
		R = signed_difference(rightSeg->b2, anchor2);
		if (rightSeg->type == diagSeg) R -= signed_difference(rightSeg->b1, anchor1);
	}
	if (reversed) {
		sgnpos temp = 0;
		if      ((leftSeg == NULL) && (rightSeg != NULL)) { L = -R + 1; R = N + 1; }
		else if ((leftSeg != NULL) && (rightSeg == NULL)) { R = -L - 1; L = 0;     }
		else if ((leftSeg != NULL) && (rightSeg != NULL)) { temp = -L - 1; L = -R + 1; R = temp; }
	}

	tbrow_needed(minTbRowsNeeded);
	tbRow[0] = 0;
	tbp = tb->space;

	tbNeeded = yDropTail;
	if (tbNeeded > tbLen) suicide("not enough space in trace_back array");

	SoaDp16Buf* dpBuf   = &tls_soa16;
	SoaDp32Buf* dpBuf32 = &tls_soa32;
	soa32_ensure(dpBuf, dpBuf32, (u32)tbNeeded);
	score* prevCC = dpBuf32->cc0;
	score* prevDD = dpBuf32->dd0;
	score* curCC  = dpBuf32->cc1;
	score* curDD  = dpBuf32->dd1;

	{
		score cTemp = 0, c = -gapOE;
		prevCC[0] = 0;
		prevDD[0] = c;
		*(tbp++) = 0;
		for (col = 1; (col <= N) && (cTemp >= -yDrop); col++) {
			prevCC[col] = cTemp = c;
			prevDD[col] = c - gapOE;
			c -= gapE;
			*(tbp++) = cFromI;
		}
		LY = 0;
		RY = col;
		tls_env_max_row  = 0;
		tls_env_max_ry   = RY;
		tls_env_min_reld = -(int64_t)RY;
		tls_env_max_reld = 0;
	}

	for (row = 1; row <= M; row++) {
		prevLY = LY;
		tls_env_max_row = row;
		if (RY > tls_env_max_ry) tls_env_max_ry = RY;
		{
			int64_t d_lo = (int64_t)row - (int64_t)RY;
			int64_t d_hi = (int64_t)row - (int64_t)LY;
			if (d_lo < tls_env_min_reld) tls_env_min_reld = d_lo;
			if (d_hi > tls_env_max_reld) tls_env_max_reld = d_hi;
		}
		update_LR_bounds(reversed, &rightSeg, &leftSeg, &rightAlign, &leftAlign,
		                 row, anchor1, anchor2, &L, &R, &LY, &RY);
		if (RY < LY) RY = LY;
		if (RY > tls_env_max_ry) tls_env_max_ry = RY;
		{
			int64_t d_lo = (int64_t)row - (int64_t)RY;
			int64_t d_hi = (int64_t)row - (int64_t)LY;
			if (d_lo < tls_env_min_reld) tls_env_min_reld = d_lo;
			if (d_hi > tls_env_max_reld) tls_env_max_reld = d_hi;
		}
		u32 maskNeed = (RY >= prevLY) ? (RY - prevLY + 2u) : 2u;
		tbNeeded = (int)(RY - LY) + yDropTail;
		u32 bufNeed = (u32)tbNeeded > maskNeed ? (u32)tbNeeded : maskNeed;
		if (bufNeed + 128u > dpBuf32->cap || bufNeed + 128u > dpBuf->cap) {
			int curIs1 = (curCC == dpBuf32->cc1);
			soa32_ensure(dpBuf, dpBuf32, bufNeed);
			if (curIs1) { prevCC = dpBuf32->cc0; prevDD = dpBuf32->dd0; curCC = dpBuf32->cc1; curDD = dpBuf32->dd1; }
			else        { prevCC = dpBuf32->cc1; prevDD = dpBuf32->dd1; curCC = dpBuf32->cc0; curDD = dpBuf32->dd0; }
		}

		u32 maskTag = 0;
		if (active != NULL || alignList != NULL) {
			dpBuf->tag32++;
			if (dpBuf->tag32 == 0) {
				memset(dpBuf->mask, 0, (size_t)dpBuf->cap * sizeof(u32));
				dpBuf->tag32 = 1;
			}
			maskTag = dpBuf->tag32;
			update_active_segs(reversed, &active, &alignList, dpBuf->mask - prevLY, maskTag,
			                   row, anchor1, anchor2, LY, RY);
		}

		tbrow_needed(row + 1);
		if ((tbp - tb->space) + tbNeeded >= tbLen) {
			if (tls_spec_mode) { tls_spec_truncated = 1; goto dp32_finished; }
			if (gapped_extend_inhibitTruncationReport) goto dp32_finished;
			if (!reversed)
				fprintf(stderr, "truncating alignment ending at (" unsposCommaFmt ");",
				        end1 + anchor1 + 1, end2 + anchor2 + 1);
			else
				fprintf(stderr, "truncating alignment starting at (" unsposCommaFmt ");",
				        anchor1 + 2 - end1, anchor2 + 2 - end2);
			fprintf(stderr, "  anchor at (" unsposCommaFmt ")\n", anchor1, anchor2);
			if (!haveReportedTruncation) {
				haveReportedTruncation = true;
				fprintf(stderr, "truncation can be reduced by using --allocate:traceback to increase traceback memory\n");
			}
			goto dp32_finished;
		}
		tbRow[row] = (u32)((tbp - tb->space) - LY);

		const score* sub = allSub[A[row]];
		const u32* dpMask = dpBuf->mask;
		const int has_active = (active != NULL);
		unspos colEnd = (RY <= N + 1) ? RY : (N + 1);
		col = LY;
		npCol = col;
		score i_cur = negInf, c_cur = negInf;
		u32 q = 0;

		for (; col < colEnd; col++) {
			u32 p = col - prevLY;
			score d = prevDD[p];
			score c = c_cur;
			score thresh = bestScore - yDrop;

			if (has_active && dpMask[p] == maskTag) {
				c_cur = prevCC[p] + sub[B[col + 1]];
				if (col == LY) LY++;
				else { i_cur = negInf; curDD[q] = curCC[q] = negInf; q++; }
				*(tbp++) = 0;
				continue;
			}
			if ((d > c) || (i_cur > c)) {
				if (d >= i_cur) { c = d; link = cFromD | iExtend | dExtend; }
				else            { c = i_cur; link = cFromI | iExtend | dExtend; }
				if (c < thresh) {
					c_cur = prevCC[p] + sub[B[col + 1]];
					if (col == LY) LY++;
					else { i_cur = negInf; curDD[q] = curCC[q] = negInf; q++; }
					*(tbp++) = 0;
					continue;
				}
				i_cur -= gapE;
				curDD[q] = d - gapE;
			} else {
				if (c < thresh) {
					c_cur = prevCC[p] + sub[B[col + 1]];
					if (col == LY) LY++;
					else { i_cur = negInf; curDD[q] = curCC[q] = negInf; q++; }
					*(tbp++) = 0;
					continue;
				}
				if (c >= bestScore) { bestScore = c; end1 = row; end2 = col; endIsBoundary = false; }
				if ((!trimToPeak) && (c >= boundaryScore) && ((row == M) || (col == N))) {
					boundaryScore = c; end1 = row; end2 = col; endIsBoundary = true;
				}
				score cOpen = c - gapOE;
				d -= gapE;
				if (cOpen > d) { curDD[q] = cOpen; link = cFromC; }
				else           { curDD[q] = d;     link = cFromC | dExtend; }
				i_cur -= gapE;
				if (cOpen > i_cur) i_cur = cOpen;
				else               link |= iExtend;
			}
			npCol = col;
			curCC[q] = c;
			q++;
			c_cur = prevCC[p] + sub[B[col + 1]];
			*(tbp++) = link;
		}

		if (LY >= RY) goto dp32_finished;

		NN = ((rightSeg != NULL) && (R > 0)) ? (R - 1) : ((sgnpos)N);
		if (RY > npCol + 1) {
			RY = npCol + 1;
			q = RY - LY;
		} else {
			score thresh = bestScore - yDrop;
			while ((i_cur >= thresh) && (((sgnpos)RY) <= NN)) {
				curCC[q] = i_cur;
				curDD[q] = i_cur - gapOE;
				q++;
				i_cur -= gapE;
				*(tbp++) = cFromI;
				RY++;
			}
		}
		if (((sgnpos)RY) <= NN) {
			curCC[q] = negInf;
			curDD[q] = negInf;
			RY++;
		}
		if (RY > tls_env_max_ry) tls_env_max_ry = RY;
		{
			int64_t d_lo = (int64_t)row - (int64_t)RY;
			int64_t d_hi = (int64_t)row - (int64_t)LY;
			if (d_lo < tls_env_min_reld) tls_env_min_reld = d_lo;
			if (d_hi > tls_env_max_reld) tls_env_max_reld = d_hi;
		}
		score* tmpCC = prevCC; prevCC = curCC; curCC = tmpCC;
		score* tmpDD = prevDD; prevDD = curDD; curDD = tmpDD;
	}

dp32_finished:
	*(_end1) = row = end1;
	*(_end2) = col = end2;
	{
		u8  runOp  = 0xFFu;
		u32 runLen = 0u;
		for (prevOp = 0; (row >= 1) || (col > 0); prevOp = op) {
			link = tb->space[tbRow[row] + col];
			op = link & cidBits;
			if ((prevOp == cFromI) && ((link & iExtend) != 0)) op = cFromI;
			if ((prevOp == cFromD) && ((link & dExtend) != 0)) op = cFromD;
			u8 curOp;
			if      (op == cFromI) {         col--; curOp = cFromI; }
			else if (op == cFromD) { row--;         curOp = cFromD; }
			else                   { row--;  col--; curOp = 0;      }
			if (curOp == runOp) {
				runLen++;
			} else {
				if (runLen > 0u) {
					if      (runOp == cFromI) edit_script_ins(script, runLen);
					else if (runOp == cFromD) edit_script_del(script, runLen);
					else                      edit_script_sub(script, runLen);
				}
				runOp  = curOp;
				runLen = 1u;
			}
		}
		if (runLen > 0u) {
			if      (runOp == cFromI) edit_script_ins(script, runLen);
			else if (runOp == cFromD) edit_script_del(script, runLen);
			else                      edit_script_sub(script, runLen);
		}
	}
	filter_active_segs(&active, 2);
	return endIsBoundary ? boundaryScore : bestScore;
	}

// M4A 32-lane hardware-saturated int16/uint16 AVX-512BW DP:
// - 2-cycle loop-carried dependency on i_cur (in-register ZMM)
// - Full 5-step SEGMENTED Kogge-Stone for ARBITRARY non-contiguous pruning masks in BOTH Phase B & Phase C!
//   Eliminates ~100M remaining scalar cells (~99.99% of all DP cells run pure AVX-512BW!)
// - Out-of-line rare scalar fallback -> low register pressure in hot loop
static score ydrop_one_sided_align
   (alignio*	io,
	int			reversed,
	u8*			A,
	u8*			B,
	unspos		M,
	unspos		N,
	int			trimToPeak,
	editscript** script,
	unspos*		_end1,
	unspos*		_end2)
	{
	tls_env_max_row  = 0;
	tls_env_max_ry   = 0;
	tls_env_min_reld = 0;
	tls_env_max_reld = 0;
	if ((N <= 0) || (M <= 0))
		{ *(_end1) = *(_end2) = 0; return 0; }

#if !defined(__AVX512BW__) && !defined(__AVX2__) && !defined(__ARM_FEATURE_SVE2)
	return ydrop_one_sided_align_scalar32(io, reversed, A, B, M, N, trimToPeak, script, _end1, _end2);
#else
#if defined(__ARM_FEATURE_SVE2)
	if (svcnth() != 32u)
		return ydrop_one_sided_align_scalar32(io, reversed, A, B, M, N, trimToPeak, script, _end1, _end2);
#endif
	tback*		tb;
	u8*			tbp;
	int			tbLen;
	int			tbNeeded;
	unspos		anchor1, anchor2;
	scorerow*	allSub;
	score*		sub;
	score		gapOE, gapE;
	score		yDrop;
	int			yDropTail;

	unspos		row, col = 0;
	sgnpos		L, R;
	unspos		LY, RY;
	unspos		prevLY, prevRY;
	sgnpos		NN;
	unspos		npCol;
	unspos		end1, end2;
	int			endIsBoundary;
	score		bestScore;
	score		boundaryScore;
	activeseg*	active;
	galign*		alignList;
	galign*		rightAlign, *leftAlign;
	aliseg*		rightSeg,   *leftSeg;
	u8			link = 0;
	u8			op, prevOp;
	ensure_sub32_lut(io->scoring);
	allSub = io->scoring->sub;
	gapE   = io->scoring->gapExtend;
	gapOE  = io->scoring->gapOpen + gapE;
	yDrop  = io->yDrop;

	if (__builtin_expect(!(tls_sub32_ok && trimToPeak &&
	                       io->scoring->gapOpen >= 0 &&
	                       gapE > 0 && gapE <= 300 &&
	                       gapOE >= gapE && gapOE <= 10000 &&
	                       yDrop >= 0 && yDrop <= 14000), 0)) {
		return ydrop_one_sided_align_scalar32(io, reversed, A, B, M, N, trimToPeak, script, _end1, _end2);
	}

	tb    = io->tb;
	tbLen = tb->size;

	if (gapE != 0)
		yDropTail = (yDrop / gapE) + 6;
	else {
		int maxYDropTail = 500 * 1000;
		yDropTail = (N < (unsigned int)maxYDropTail) ? (int)(N + 1) : maxYDropTail;
	}

	L = 0;
	R = N + 1;
	anchor1 = io->anchor1;
	anchor2 = io->anchor2;

	leftSeg = io->leftSeg;
	if (leftSeg != NULL) {
		L = signed_difference(leftSeg->b2, anchor2);
		if (leftSeg->type == diagSeg)
			L -= signed_difference(leftSeg->b1, anchor1);
	}
	rightSeg = io->rightSeg;
	if (rightSeg != NULL) {
		R = signed_difference(rightSeg->b2, anchor2);
		if (rightSeg->type == diagSeg)
			R -= signed_difference(rightSeg->b1, anchor1);
	}
	if (reversed) {
		sgnpos temp = 0;
		if      ((leftSeg == NULL) && (rightSeg != NULL)) { L = -R + 1; R = N + 1; }
		else if ((leftSeg != NULL) && (rightSeg == NULL)) { R = -L - 1; L = 0;     }
		else if ((leftSeg != NULL) && (rightSeg != NULL)) { temp = -L - 1; L = -R + 1; R = temp; }
	}

	active     = NULL;
	rightAlign = io->rightAlign;
	leftAlign  = io->leftAlign;
	alignList  = (!reversed) ? io->aboveList : io->belowList;

	tbrow_needed(minTbRowsNeeded);
	u32* local_tbRow    = tbRow;
	u32  local_tbRowLen = tbRowLen;
	local_tbRow[0] = 0;
	tbp = tb->space;

	tbNeeded = yDropTail;
	if (tbNeeded > tbLen)
		suicide("not enough space in trace_back array");

	SoaDp16Buf* dpBuf = &tls_soa16;
	soa16_ensure(dpBuf, (u32)tbNeeded);

	int16_t* prevCC = dpBuf->cc0;
	int16_t* prevDD = dpBuf->dd0;
	int16_t* curCC  = dpBuf->cc1;
	int16_t* curDD  = dpBuf->dd1;

	int32_t baseScore = 0;
	int32_t bestRel   = 0;
	unspos  env_max_row  = 0;
	unspos  env_max_ry   = 0;
	int64_t env_min_reld = 0;
	int64_t env_max_reld = 0;
	const int track_env  = tls_spec_mode;

	// Row 0
	{
		score cTemp = 0;
		score c = -gapOE;
		prevCC[0] = 0;
		prevDD[0] = (int16_t)c;
		*(tbp++) = 0;
		for (col = 1; (col <= N) && (cTemp >= -yDrop); col++) {
			prevCC[col] = (int16_t)(cTemp = c);
			prevDD[col] = clamp16(c - gapOE);
			c -= gapE;
			*(tbp++) = cFromI;
		}
		LY = 0;
		RY = col;
		env_max_ry   = RY;
		env_min_reld = -(int64_t)RY;
	}

#if defined(__AVX512BW__)
	// Hoisted AVX-512BW constants
	const __m512i v_gapE       = _mm512_set1_epi16((int16_t)gapE);
	const __m512i v_gapOE      = _mm512_set1_epi16((int16_t)gapOE);
	const __m512i v_neginf     = _mm512_set1_epi16(NEG_INF_16);
	const __m512i v_zero       = _mm512_setzero_si512();
	const __m512i v_31         = _mm512_set1_epi16(31);
	const __m512i v_31E        = _mm512_set1_epi16((int16_t)(31 * gapE));
	const __m512i v_32E        = _mm512_set1_epi16((int16_t)(32 * gapE));
	const __m512i v_cFromD_all = _mm512_set1_epi16(cFromD | iExtend | dExtend);
	const __m512i v_cFromI_all = _mm512_set1_epi16(cFromI | iExtend | dExtend);
	const __m512i v_dExt       = _mm512_set1_epi16(dExtend);
	const __m512i v_iExt       = _mm512_set1_epi16(iExtend);
	const __m256i v_cFromI_b32 = _mm256_set1_epi8((char)cFromI);

	int16_t kE_arr[32]         __attribute__((aligned(64)));
	int16_t km1E_arr[32]       __attribute__((aligned(64)));
	int16_t kp1E_arr[32]       __attribute__((aligned(64)));
	int16_t bias_oe_kE_arr[32] __attribute__((aligned(64)));
	for (int k = 0; k < 32; k++) {
		kE_arr[k]         = (int16_t)(k * gapE);
		km1E_arr[k]       = (int16_t)(k > 0 ? (k - 1) * gapE : 0);
		kp1E_arr[k]       = (int16_t)((k + 1) * gapE);
		bias_oe_kE_arr[k] = (int16_t)(uint16_t)(32768u - (uint32_t)gapOE + (uint32_t)(k * gapE));
	}
	const __m512i v_kE         = _mm512_load_si512((const void *)kE_arr);
	const __m512i v_km1_E      = _mm512_load_si512((const void *)km1E_arr);
	const __m512i v_kp1_E      = _mm512_load_si512((const void *)kp1E_arr);
	const __m512i v_bias_oe_kE = _mm512_load_si512((const void *)bias_oe_kE_arr);

	static const int16_t idx_c02_arr[32] __attribute__((aligned(64))) = {
		 0, 0, 0, 0, 0, 0, 0, 0,  7, 7, 7, 7, 7, 7, 7, 7,
		 0, 0, 0, 0, 0, 0, 0, 0, 23,23,23,23,23,23,23,23};
	static const int16_t idx_c1_arr[32] __attribute__((aligned(64))) = {
		 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
		15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15};
	static const int16_t idx_sh1_arr[32] __attribute__((aligned(64))) = {
		 0, 0, 1, 2, 3, 4, 5, 6,  7, 8, 9,10,11,12,13,14,
		15,16,17,18,19,20,21,22, 23,24,25,26,27,28,29,30};
	const __m512i v_idx_c02 = _mm512_load_si512((const void *)idx_c02_arr);
	const __m512i v_idx_c1  = _mm512_load_si512((const void *)idx_c1_arr);
	const __m512i v_idx_sh1 = _mm512_load_si512((const void *)idx_sh1_arr);
	const __m512i v_idx31   = _mm512_set1_epi16(31);

	end1 = end2 = 0;
	bestScore = 0;
	boundaryScore = negInf;
	endIsBoundary = false;

	for (row = 1; row <= M; row++) {
		prevLY = LY;
		prevRY = RY;
		if (track_env) {
			env_max_row = row;
			int64_t d_hi0 = (int64_t)row - (int64_t)LY;
			if (d_hi0 > env_max_reld) env_max_reld = d_hi0;
		}

		if (__builtin_expect(bestRel > 18000, 0)) {
			int32_t delta = bestRel - 10000;
			__m512i v_delta = _mm512_set1_epi16((int16_t)delta);
			u32 pw = prevRY - prevLY;
			u32 k = 0;
			for (; k + 32u <= pw; k += 32u) {
				__m512i vc = _mm512_subs_epi16(_mm512_loadu_si512((const void *)(prevCC + k)), v_delta);
				__m512i vd = _mm512_subs_epi16(_mm512_loadu_si512((const void *)(prevDD + k)), v_delta);
				_mm512_storeu_si512((void *)(prevCC + k), vc);
				_mm512_storeu_si512((void *)(prevDD + k), vd);
			}
			for (; k < pw; k++) {
				prevCC[k] = clamp16((int32_t)prevCC[k] - delta);
				prevDD[k] = clamp16((int32_t)prevDD[k] - delta);
			}
			baseScore += delta;
			bestRel   -= delta;
		}

		if (__builtin_expect(leftSeg != NULL || rightSeg != NULL, 0)) {
			update_LR_bounds(reversed,
			                 &rightSeg, &leftSeg, &rightAlign, &leftAlign,
			                 row, anchor1, anchor2, &L, &R, &LY, &RY);
			if (RY < LY) RY = LY;
			if (track_env) {
				if (RY > env_max_ry) env_max_ry = RY;
				int64_t d_lo = (int64_t)row - (int64_t)RY;
				int64_t d_hi = (int64_t)row - (int64_t)LY;
				if (d_lo < env_min_reld) env_min_reld = d_lo;
				if (d_hi > env_max_reld) env_max_reld = d_hi;
			}
		}

		u32 maskNeed = (RY >= prevLY) ? (RY - prevLY + 2u) : 2u;
		tbNeeded = (int)(RY - LY) + yDropTail;
		u32 bufNeed = (u32)tbNeeded > maskNeed ? (u32)tbNeeded : maskNeed;
		if (__builtin_expect(bufNeed + 128u > dpBuf->cap, 0)) {
			int curIs1 = (curCC == dpBuf->cc1);
			soa16_ensure(dpBuf, bufNeed);
			if (curIs1) { prevCC = dpBuf->cc0; prevDD = dpBuf->dd0; curCC = dpBuf->cc1; curDD = dpBuf->dd1; }
			else        { prevCC = dpBuf->cc1; prevDD = dpBuf->dd1; curCC = dpBuf->cc0; curDD = dpBuf->dd0; }
		}

		u32 maskTag = 0;
		if (__builtin_expect(active != NULL || alignList != NULL, 0)) {
			dpBuf->tag32++;
			if (__builtin_expect(dpBuf->tag32 == 0, 0)) {
				memset(dpBuf->mask, 0, (size_t)dpBuf->cap * sizeof(u32));
				dpBuf->tag32 = 1;
			}
			maskTag = dpBuf->tag32;
			update_active_segs(reversed, &active, &alignList, dpBuf->mask - prevLY, maskTag,
			                   row, anchor1, anchor2, LY, RY);
		}

		if (__builtin_expect(row + 1u > local_tbRowLen, 0)) {
			tbrow_needed(row + 1u);
			local_tbRow    = tbRow;
			local_tbRowLen = tbRowLen;
		}
		if (__builtin_expect((tbp - tb->space) + tbNeeded >= tbLen, 0)) {
			if (track_env) {
				tls_spec_truncated = 1;
				goto dp_finished;
			}
			if (gapped_extend_inhibitTruncationReport)
				goto dp_finished;
			if (!reversed)
				fprintf(stderr, "truncating alignment ending at (" unsposCommaFmt ");",
				        end1 + anchor1 + 1, end2 + anchor2 + 1);
			else
				fprintf(stderr, "truncating alignment starting at (" unsposCommaFmt ");",
				        anchor1 + 2 - end1, anchor2 + 2 - end2);
			fprintf(stderr, "  anchor at (" unsposCommaFmt ")\n", anchor1, anchor2);
			if (!haveReportedTruncation) {
				haveReportedTruncation = true;
				fprintf(stderr, "truncation can be reduced by using --allocate:traceback to increase traceback memory\n");
			}
			goto dp_finished;
		}
		local_tbRow[row] = (u32)((tbp - tb->space) - LY);

		u8 aCh = A[row];
		sub = allSub[aCh];
		unspos colEnd = (RY <= N + 1) ? RY : (N + 1);
		col = LY;
		npCol = col;
		int32_t i_cur = (int32_t)NEG_INF_16;
		int32_t c_cur = (int32_t)NEG_INF_16;
		u32 q = 0;
		const u32* dpMask = dpBuf->mask;
		const int has_active = (active != NULL);

		if (__builtin_expect(trimToPeak && (colEnd > col), 1)) {
			const __m512i v_sub_row = _mm512_load_si512((const void *)tls_sub32[aCh]);
			// --- Phase A: AVX-512 accelerated left-peeling (full 32-lane blocks + masked <32 tail) ---
			// Peels all leading pruned cells in O(width/32) SIMD steps, then evaluates the single left-edge
			// surviving cell (col == LY, where new diagonal bestRel peaks occur on ~80% of rows!) so Phase B
			// already sees the updated bestRel/v_thresh and avoids dp_scalar_block_fallback (<0.08%)!
			if (!has_active) {
				int32_t thresh0 = bestRel - yDrop;
				u32 p0 = col - prevLY;
				if ((int32_t)prevDD[p0] < thresh0) {
					c_cur = clamp16((int32_t)prevCC[p0] + sub[B[col + 1]]);
					LY++;
					*(tbp++) = 0;
					col++;
					int found_surv = 0;
					const __m512i v_th0 = _mm512_set1_epi16((int16_t)thresh0);
					while (col + 32u <= colEnd) {
						u32 pk = col - prevLY;
						__m512i vpcc = _mm512_loadu_si512((const void *)(prevCC + pk - 1));
						__m512i vb   = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(B + col)));
						__m512i vcd  = _mm512_adds_epi16(vpcc, _mm512_permutexvar_epi16(_mm512_and_si512(vb, v_31), v_sub_row));
						__m512i vd   = _mm512_loadu_si512((const void *)(prevDD + pk));
						__mmask32 ms = _mm512_cmpge_epi16_mask(_mm512_max_epi16(vcd, vd), v_th0);
						if (ms == 0u) {
							_mm256_storeu_si256((__m256i *)tbp, _mm256_setzero_si256());
							LY += 32u; tbp += 32u; col += 32u;
							if (col < colEnd)
								c_cur = clamp16((int32_t)prevCC[col - prevLY - 1u] + sub[B[col]]);
						} else {
							u32 sk = (u32)__builtin_ctz((uint32_t)ms);
							if (sk > 0u) {
								_mm256_storeu_si256((__m256i *)tbp, _mm256_setzero_si256());
								LY += sk; tbp += sk; col += sk;
								c_cur = clamp16((int32_t)prevCC[col - prevLY - 1u] + sub[B[col]]);
							}
							found_surv = 1;
							break;
						}
					}
					if (!found_surv && col < colEnd) {
						u32 rem0 = colEnd - col;
						__mmask32 rm0 = (__mmask32)((1u << rem0) - 1u);
						u32 pk = col - prevLY;
						__m512i vpcc = _mm512_maskz_loadu_epi16(rm0, (const void *)(prevCC + pk - 1));
						__m512i vb   = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(rm0, (const void *)(B + col)));
						__m512i vcd  = _mm512_adds_epi16(vpcc, _mm512_permutexvar_epi16(_mm512_and_si512(vb, v_31), v_sub_row));
						__m512i vd   = _mm512_mask_loadu_epi16(v_neginf, rm0, (const void *)(prevDD + pk));
						__mmask32 ms = rm0 & _mm512_cmpge_epi16_mask(_mm512_max_epi16(vcd, vd), v_th0);
						if (ms == 0u) {
							_mm256_mask_storeu_epi8((void *)tbp, rm0, _mm256_setzero_si256());
							LY += rem0; tbp += rem0; col += rem0;
						} else {
							u32 sk = (u32)__builtin_ctz((uint32_t)ms);
							if (sk > 0u) {
								__mmask32 skm = (__mmask32)((1u << sk) - 1u);
								_mm256_mask_storeu_epi8((void *)tbp, skm, _mm256_setzero_si256());
								LY += sk; tbp += sk; col += sk;
								c_cur = clamp16((int32_t)prevCC[col - prevLY - 1u] + sub[B[col]]);
							}
						}
					}
				}
			}
			while (col < colEnd) {
				u32 p = col - prevLY;
				int32_t d = (int32_t)prevDD[p];
				int32_t c = c_cur;
				int32_t thresh = bestRel - yDrop;

				if (has_active && dpMask[p] == maskTag) {
					c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
					LY++;
					*(tbp++) = 0;
					col++;
					continue;
				}
				if ((d > c) || (i_cur > c)) {
					if (d >= i_cur) { c = d; link = cFromD | iExtend | dExtend; }
					else            { c = i_cur; link = cFromI | iExtend | dExtend; }
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						LY++;
						*(tbp++) = 0;
						col++;
						continue;
					}
					i_cur = clamp16(i_cur - gapE);
					curDD[0] = clamp16(d - gapE);
				} else {
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						LY++;
						*(tbp++) = 0;
						col++;
						continue;
					}
					if (c >= bestRel) { bestRel = c; bestScore = baseScore + c; end1 = row; end2 = col; endIsBoundary = false; }
					int32_t cOpen = c - gapOE;
					d = clamp16(d - gapE);
					if (cOpen > d) { curDD[0] = clamp16(cOpen); link = cFromC; }
					else           { curDD[0] = (int16_t)d;     link = cFromC | dExtend; }
					i_cur = clamp16(i_cur - gapE);
					if (cOpen > i_cur) i_cur = clamp16(cOpen);
					else               link |= iExtend;
				}
				npCol = col;
				curCC[0] = (int16_t)c;
				c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
				*(tbp++) = link;
				q = 1;
				col++;
				break;
			}

			// --- Phase B + C: 32-lane AVX-512BW (with Segmented Kogge-Stone for ANY m_pruned!) ---
			if (col < colEnd && col > prevLY) {
				const __m512i v_mtag    = _mm512_set1_epi32((int)maskTag);
				__m512i v_best   = _mm512_set1_epi16((int16_t)bestRel);
				__m512i v_thresh = _mm512_set1_epi16((int16_t)(bestRel - yDrop));
				__m512i v_iin_u  = _mm512_set1_epi16((int16_t)to_biased_u16(i_cur));

				while (col + 32u <= colEnd) {
					u32 p = col - prevLY;

					if (__builtin_expect(has_active, 0)) {
						__mmask16 mm0 = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512((const void *)(dpMask + p)),       v_mtag);
						__mmask16 mm1 = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512((const void *)(dpMask + p + 16u)), v_mtag);
						if (__builtin_expect((mm0 | mm1) != 0, 0)) {
							i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_iin_u), 0));
							i_cur = dp_scalar_block_fallback(
								prevCC, prevDD, curCC + q, curDD + q,
								dpMask, maskTag, 1, B, sub, tbp,
								col, prevLY, 32u, gapE, gapOE, yDrop,
								baseScore, &bestRel, &bestScore,
								row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
							q += 32u; tbp += 32u; col += 32u;
							v_best   = _mm512_set1_epi16((int16_t)bestRel);
							v_thresh = _mm512_set1_epi16((int16_t)(bestRel - yDrop));
							v_iin_u  = _mm512_set1_epi16((int16_t)to_biased_u16(i_cur));
							continue;
						}
					}

					// 1. Diagonal scores + prevDD
					__m512i v_pcc = _mm512_loadu_si512((const void *)(prevCC + p - 1));
					__m512i v_b   = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(B + col)));
					__m512i v_sub = _mm512_permutexvar_epi16(_mm512_and_si512(v_b, v_31), v_sub_row);
					__m512i v_cd  = _mm512_adds_epi16(v_pcc, v_sub);
					__m512i v_d   = _mm512_loadu_si512((const void *)(prevDD + p));

					// 2. Unbroken biased-uint16 Kogge-Stone (independent of v_iin_u!)
					__mmask32 m_cand = _mm512_cmpge_epi16_mask(v_cd, v_d) & _mm512_cmpge_epi16_mask(v_cd, v_thresh);
					__m512i v_u0 = _mm512_maskz_add_epi16(m_cand, v_cd, v_bias_oe_kE);
					__m512i v_u  = _mm512_max_epu16(v_u0, _mm512_bslli_epi128(v_u0, 2));
					v_u = _mm512_max_epu16(v_u, _mm512_bslli_epi128(v_u, 4));
					v_u = _mm512_max_epu16(v_u, _mm512_bslli_epi128(v_u, 8));
					v_u = _mm512_max_epu16(v_u, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_u));
					v_u = _mm512_max_epu16(v_u, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_u));

					// 3. Combine with incoming v_iin_u (2-cycle loop-carried dependency!)
					__m512i v_u_prev  = _mm512_maskz_permutexvar_epi16(0xFFFFFFFEu, v_idx_sh1, v_u);
					__m512i v_i_u     = _mm512_max_epu16(_mm512_subs_epu16(v_u_prev, v_km1_E),
					                                     _mm512_subs_epu16(v_iin_u,  v_kE));
					__m512i v_i       = _mm512_add_epi16(v_i_u, v_neginf);

					__m512i v_u31        = _mm512_permutexvar_epi16(v_idx31, v_u);
					__m512i v_iin_u_next = _mm512_max_epu16(_mm512_subs_epu16(v_u31,   v_31E),
					                                        _mm512_subs_epu16(v_iin_u, v_32E));

					__m512i v_di      = _mm512_max_epi16(v_d, v_i);
					__m512i v_c       = _mm512_max_epi16(v_cd, v_di);
					__mmask32 m_best   = _mm512_cmpge_epi16_mask(v_cd, v_best);
					__mmask32 m_pruned = _mm512_cmplt_epi16_mask(v_c, v_thresh);

					if (__builtin_expect((m_best == 0u) && (m_pruned == 0u), 1)) {
						// FAST PATH (~93% of all blocks)
						__mmask32 m_gap   = _mm512_cmpgt_epi16_mask(v_di, v_cd);
						__mmask32 m_dgei  = _mm512_cmpge_epi16_mask(v_d, v_i);
						__m512i v_copen   = _mm512_subs_epi16(v_cd, v_gapOE);
						__m512i v_dmE     = _mm512_subs_epi16(v_d, v_gapE);
						__m512i v_imE     = _mm512_subs_epi16(v_i, v_gapE);

						__mmask32 m_dext  = _mm512_cmpge_epi16_mask(v_dmE, v_copen);
						__mmask32 m_iext  = _mm512_cmpge_epi16_mask(v_imE, v_copen);
						__m512i v_dd_B    = _mm512_max_epi16(v_copen, v_dmE);
						__m512i v_lnk_B   = _mm512_or_si512(_mm512_maskz_mov_epi16(m_dext, v_dExt),
						                                    _mm512_maskz_mov_epi16(m_iext, v_iExt));
						__m512i v_lnk_A   = _mm512_mask_blend_epi16(m_dgei, v_cFromI_all, v_cFromD_all);

						_mm512_storeu_si512((void *)(curCC + q), v_c);
						_mm512_storeu_si512((void *)(curDD + q), _mm512_mask_blend_epi16(m_gap, v_dd_B, v_dmE));
						_mm256_storeu_si256((__m256i *)tbp, _mm512_cvtepi16_epi8(_mm512_mask_blend_epi16(m_gap, v_lnk_B, v_lnk_A)));

						v_iin_u = v_iin_u_next;
						npCol = col + 31u;
						q += 32u; tbp += 32u; col += 32u;
						continue;
					}

					if (m_best == 0u) {
						// ANY pruning pattern (all-pruned, contiguous, OR arbitrary non-contiguous holes!): 100% pure AVX-512BW!
						if (m_pruned == 0xFFFFFFFFu) {
							_mm512_storeu_si512((void *)(curCC + q), v_neginf);
							_mm512_storeu_si512((void *)(curDD + q), v_neginf);
							_mm256_storeu_si256((__m256i *)tbp, _mm256_setzero_si256());
							v_iin_u = v_zero;
							q += 32u; tbp += 32u; col += 32u;
							continue;
						}
						uint32_t surv = ~(uint32_t)m_pruned;
						uint32_t s_low = surv & (0u - surv);
						__m512i v_i_eff, v_di_e, v_c_e, v_u_seg;
						if (((surv + s_low) & surv) == 0u) {
							// Single contiguous surviving interval [a..b]: zero extra Kogge-Stone!
							v_u_seg = v_u;
							v_i_eff = (surv & 1u) ? v_i : _mm512_add_epi16(_mm512_subs_epu16(v_u_prev, v_km1_E), v_neginf);
						} else {
							// General non-contiguous holes: 5-step Segmented Kogge-Stone stopping at EVERY pruned lane!
							uint32_t s1  = surv;
							uint32_t s2  = s1 & (s1 << 1);
							uint32_t s4  = s2 & (s2 << 2);
							uint32_t s8  = s4 & (s4 << 4);
							uint32_t s16 = s8 & (s8 << 8);
							v_u_seg = _mm512_maskz_mov_epi16((__mmask32)s1, v_u0);
							v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s1,  v_u_seg, _mm512_maskz_permutexvar_epi16(0xFFFFFFFEu, v_idx_sh1, v_u_seg));
							v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s2,  v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero, 15));
							v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s4,  v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero, 14));
							v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s8,  v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero, 12));
							v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s16, v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero,  8));

							__m512i v_up  = _mm512_maskz_permutexvar_epi16(0xFFFFFFFEu, v_idx_sh1, v_u_seg);
							__m512i v_iu  = _mm512_subs_epu16(v_up, v_km1_E);
							uint32_t pm   = (uint32_t)m_pruned;
							uint32_t pre  = (pm & (0u - pm)) - 1u;
							if (pre) v_iu = _mm512_mask_max_epu16(v_iu, (__mmask32)pre, v_iu, _mm512_subs_epu16(v_iin_u, v_kE));
							v_i_eff = _mm512_add_epi16(v_iu, v_neginf);
						}
						v_di_e = _mm512_max_epi16(v_d, v_i_eff);
						v_c_e  = _mm512_max_epi16(v_cd, v_di_e);
						__mmask32 m_gap   = _mm512_cmpgt_epi16_mask(v_di_e, v_cd);
						__mmask32 m_dgei  = _mm512_cmpge_epi16_mask(v_d, v_i_eff);
						__m512i v_copen   = _mm512_subs_epi16(v_cd, v_gapOE);
						__m512i v_dmE     = _mm512_subs_epi16(v_d, v_gapE);
						__m512i v_imE     = _mm512_subs_epi16(v_i_eff, v_gapE);

						__mmask32 m_dext  = _mm512_cmpge_epi16_mask(v_dmE, v_copen);
						__mmask32 m_iext  = _mm512_cmpge_epi16_mask(v_imE, v_copen);
						__m512i v_dd_B    = _mm512_max_epi16(v_copen, v_dmE);
						__m512i v_lnk_B   = _mm512_or_si512(_mm512_maskz_mov_epi16(m_dext, v_dExt),
						                                    _mm512_maskz_mov_epi16(m_iext, v_iExt));
						__m512i v_lnk_A   = _mm512_mask_blend_epi16(m_dgei, v_cFromI_all, v_cFromD_all);
						__m512i v_dd_out  = _mm512_mask_blend_epi16(m_gap, v_dd_B, v_dmE);
						__m512i v_lnk_out = _mm512_mask_blend_epi16(m_gap, v_lnk_B, v_lnk_A);

						__mmask32 ms = (__mmask32)surv;
						_mm512_storeu_si512((void *)(curCC + q), _mm512_mask_blend_epi16(ms, v_neginf, v_c_e));
						_mm512_storeu_si512((void *)(curDD + q), _mm512_mask_blend_epi16(ms, v_neginf, v_dd_out));
						_mm256_storeu_si256((__m256i *)tbp, _mm512_cvtepi16_epi8(_mm512_maskz_mov_epi16(ms, v_lnk_out)));

						if (surv & 0x80000000u) {
							v_iin_u = _mm512_subs_epu16(_mm512_permutexvar_epi16(v_idx31, v_u_seg), v_31E);
						} else {
							v_iin_u = v_zero;
						}
						npCol = col + (31u - (u32)__builtin_clz(surv));
						q += 32u; tbp += 32u; col += 32u;
						continue;
					}

					// Handle m_best != 0 && m_pruned == 0 in pure AVX-512 whenever no cell prunes under new bestRel!
					if (m_pruned == 0u) {
						__mmask32 m_gap = _mm512_cmpgt_epi16_mask(v_di, v_cd);
						__mmask32 m_upd = (~m_gap) & m_best;
						int ok_vec = 1;
						int32_t new_best = bestRel;
						if (m_upd != 0u) {
							new_best = (int32_t)vec_hmax_i16(_mm512_mask_blend_epi16(m_upd, v_neginf, v_cd));
							if (_mm512_cmplt_epi16_mask(v_c, _mm512_set1_epi16((int16_t)(new_best - yDrop))) != 0u)
								ok_vec = 0;
						}
						if (__builtin_expect(ok_vec, 1)) {
							if (m_upd != 0u) {
								__mmask32 m_eq = m_upd & _mm512_cmpeq_epi16_mask(v_cd, _mm512_set1_epi16((int16_t)new_best));
								bestRel   = new_best;
								bestScore = baseScore + new_best;
								end1      = row;
								end2      = col + (31u - (u32)__builtin_clz((uint32_t)m_eq));
								endIsBoundary = false;
								v_best    = _mm512_set1_epi16((int16_t)new_best);
								v_thresh  = _mm512_set1_epi16((int16_t)(new_best - yDrop));
							}
							__mmask32 m_dgei  = _mm512_cmpge_epi16_mask(v_d, v_i);
							__m512i v_copen   = _mm512_subs_epi16(v_cd, v_gapOE);
							__m512i v_dmE     = _mm512_subs_epi16(v_d, v_gapE);
							__m512i v_imE     = _mm512_subs_epi16(v_i, v_gapE);
							__mmask32 m_dext  = _mm512_cmpge_epi16_mask(v_dmE, v_copen);
							__mmask32 m_iext  = _mm512_cmpge_epi16_mask(v_imE, v_copen);
							__m512i v_dd_B    = _mm512_max_epi16(v_copen, v_dmE);
							__m512i v_lnk_B   = _mm512_or_si512(_mm512_maskz_mov_epi16(m_dext, v_dExt),
							                                    _mm512_maskz_mov_epi16(m_iext, v_iExt));
							__m512i v_lnk_A   = _mm512_mask_blend_epi16(m_dgei, v_cFromI_all, v_cFromD_all);

							_mm512_storeu_si512((void *)(curCC + q), v_c);
							_mm512_storeu_si512((void *)(curDD + q), _mm512_mask_blend_epi16(m_gap, v_dd_B, v_dmE));
							_mm256_storeu_si256((__m256i *)tbp, _mm512_cvtepi16_epi8(_mm512_mask_blend_epi16(m_gap, v_lnk_B, v_lnk_A)));

							v_iin_u = v_iin_u_next;
							npCol = col + 31u;
							q += 32u; tbp += 32u; col += 32u;
							continue;
						}
					}

					// Ultra-rare (<0.001%): m_best!=0 AND m_pruned!=0 in same 32-cell block -> out-of-line exact scalar
					i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_iin_u), 0));
					i_cur = dp_scalar_block_fallback(
						prevCC, prevDD, curCC + q, curDD + q,
						dpMask, maskTag, 0, B, sub, tbp,
						col, prevLY, 32u, gapE, gapOE, yDrop,
						baseScore, &bestRel, &bestScore,
						row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
					q += 32u; tbp += 32u; col += 32u;
					v_best   = _mm512_set1_epi16((int16_t)bestRel);
					v_thresh = _mm512_set1_epi16((int16_t)(bestRel - yDrop));
					v_iin_u  = _mm512_set1_epi16((int16_t)to_biased_u16(i_cur));
				}

				// --- Phase C: Vectorized masked tail (1..31 columns, INCLUDING Segmented Kogge-Stone!) ---
				u32 rem = colEnd - col;
				if (rem > 0u) {
					u32 p = col - prevLY;
					__mmask32 rm = (__mmask32)((1u << rem) - 1u);
					int handled = 0;
					int active_hit = 0;
					if (__builtin_expect(has_active, 0)) {
						__mmask16 mm0 = _mm512_mask_cmpeq_epi32_mask((__mmask16)(rm & 0xFFFFu), _mm512_loadu_si512((const void *)(dpMask + p)),       v_mtag);
						__mmask16 mm1 = _mm512_mask_cmpeq_epi32_mask((__mmask16)(rm >> 16),    _mm512_loadu_si512((const void *)(dpMask + p + 16u)), v_mtag);
						active_hit = ((mm0 | mm1) != 0);
					}
					if (__builtin_expect(!active_hit, 1)) {
						__m512i v_pcc = _mm512_maskz_loadu_epi16(rm, (const void *)(prevCC + p - 1));
						__m512i v_b   = _mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(rm, (const void *)(B + col)));
						__m512i v_sub = _mm512_permutexvar_epi16(_mm512_and_si512(v_b, v_31), v_sub_row);
						__m512i v_cd  = _mm512_adds_epi16(v_pcc, v_sub);
						__m512i v_d   = _mm512_mask_loadu_epi16(v_neginf, rm, (const void *)(prevDD + p));

						__mmask32 m_cand = rm & _mm512_cmpge_epi16_mask(v_cd, v_d) & _mm512_cmpge_epi16_mask(v_cd, v_thresh);
						__m512i v_u0 = _mm512_maskz_add_epi16(m_cand, v_cd, v_bias_oe_kE);
						__m512i v_u  = _mm512_max_epu16(v_u0, _mm512_bslli_epi128(v_u0, 2));
						v_u = _mm512_max_epu16(v_u, _mm512_bslli_epi128(v_u, 4));
						v_u = _mm512_max_epu16(v_u, _mm512_bslli_epi128(v_u, 8));
						v_u = _mm512_max_epu16(v_u, _mm512_maskz_permutexvar_epi16(0xFF00FF00u, v_idx_c02, v_u));
						v_u = _mm512_max_epu16(v_u, _mm512_maskz_permutexvar_epi16(0xFFFF0000u, v_idx_c1,  v_u));

						__m512i v_u_prev = _mm512_maskz_permutexvar_epi16(0xFFFFFFFEu, v_idx_sh1, v_u);
						__m512i v_i_u    = _mm512_max_epu16(_mm512_subs_epu16(v_u_prev, v_km1_E),
						                                    _mm512_subs_epu16(v_iin_u,  v_kE));
						__m512i v_i      = _mm512_add_epi16(v_i_u, v_neginf);

						__m512i v_di      = _mm512_max_epi16(v_d, v_i);
						__m512i v_c       = _mm512_max_epi16(v_cd, v_di);
						__mmask32 m_best   = rm & _mm512_cmpge_epi16_mask(v_cd, v_best);
						__mmask32 m_pruned = rm & _mm512_cmplt_epi16_mask(v_c, v_thresh);

						if (m_pruned == 0u) {
							__mmask32 m_gap = _mm512_cmpgt_epi16_mask(v_di, v_cd);
							__mmask32 m_upd = (~m_gap) & m_best;
							int ok_vec = 1;
							int32_t new_best = bestRel;
							if (m_upd != 0u) {
								new_best = (int32_t)vec_hmax_i16(_mm512_mask_blend_epi16(m_upd, v_neginf, v_cd));
								if ((rm & _mm512_cmplt_epi16_mask(v_c, _mm512_set1_epi16((int16_t)(new_best - yDrop)))) != 0u)
									ok_vec = 0;
							}
							if (ok_vec) {
								if (m_upd != 0u) {
									__mmask32 m_eq = m_upd & _mm512_cmpeq_epi16_mask(v_cd, _mm512_set1_epi16((int16_t)new_best));
									bestRel   = new_best;
									bestScore = baseScore + new_best;
									end1      = row;
									end2      = col + (31u - (u32)__builtin_clz((uint32_t)m_eq));
									endIsBoundary = false;
								}
								__mmask32 m_dgei  = _mm512_cmpge_epi16_mask(v_d, v_i);
								__m512i v_copen   = _mm512_subs_epi16(v_cd, v_gapOE);
								__m512i v_dmE     = _mm512_subs_epi16(v_d, v_gapE);
								__m512i v_imE     = _mm512_subs_epi16(v_i, v_gapE);
								__mmask32 m_dext  = _mm512_cmpge_epi16_mask(v_dmE, v_copen);
								__mmask32 m_iext  = _mm512_cmpge_epi16_mask(v_imE, v_copen);
								__m512i v_dd_B    = _mm512_max_epi16(v_copen, v_dmE);
								__m512i v_lnk_B   = _mm512_or_si512(_mm512_maskz_mov_epi16(m_dext, v_dExt),
								                                    _mm512_maskz_mov_epi16(m_iext, v_iExt));
								__m512i v_lnk_A   = _mm512_mask_blend_epi16(m_dgei, v_cFromI_all, v_cFromD_all);

								_mm512_mask_storeu_epi16((void *)(curCC + q), rm, v_c);
								_mm512_mask_storeu_epi16((void *)(curDD + q), rm, _mm512_mask_blend_epi16(m_gap, v_dd_B, v_dmE));
								_mm256_mask_storeu_epi8((void *)tbp, rm, _mm512_cvtepi16_epi8(_mm512_mask_blend_epi16(m_gap, v_lnk_B, v_lnk_A)));

								__m512i v_i_exit = _mm512_max_epu16(_mm512_subs_epu16(v_u, v_kE),
								                                    _mm512_subs_epu16(v_iin_u, v_kp1_E));
								__m512i v_sel = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)(rem - 1u)), v_i_exit);
								i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_sel), 0));
								npCol = col + rem - 1u;
								q += rem; tbp += rem; col += rem;
								handled = 1;
							}
						} else if (m_best == 0u) {
							uint32_t surv = ((uint32_t)rm) & ~((uint32_t)m_pruned);
							if (surv == 0u) {
								_mm512_mask_storeu_epi16((void *)(curCC + q), rm, v_neginf);
								_mm512_mask_storeu_epi16((void *)(curDD + q), rm, v_neginf);
								_mm256_mask_storeu_epi8((void *)tbp, rm, _mm256_setzero_si256());
								i_cur = (int32_t)NEG_INF_16;
								q += rem; tbp += rem; col += rem;
								handled = 1;
							} else {
								uint32_t s_low = surv & (0u - surv);
								__m512i v_i_eff, v_u_seg;
								if (((surv + s_low) & surv) == 0u) {
									v_u_seg = v_u;
									v_i_eff = (surv & 1u) ? v_i : _mm512_add_epi16(_mm512_subs_epu16(v_u_prev, v_km1_E), v_neginf);
								} else {
									uint32_t s1  = surv;
									uint32_t s2  = s1 & (s1 << 1);
									uint32_t s4  = s2 & (s2 << 2);
									uint32_t s8  = s4 & (s4 << 4);
									uint32_t s16 = s8 & (s8 << 8);
									v_u_seg = _mm512_maskz_mov_epi16((__mmask32)s1, v_u0);
									v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s1,  v_u_seg, _mm512_maskz_permutexvar_epi16(0xFFFFFFFEu, v_idx_sh1, v_u_seg));
									v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s2,  v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero, 15));
									v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s4,  v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero, 14));
									v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s8,  v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero, 12));
									v_u_seg = _mm512_mask_max_epu16(v_u_seg, (__mmask32)s16, v_u_seg, _mm512_alignr_epi32(v_u_seg, v_zero,  8));

									__m512i v_up = _mm512_maskz_permutexvar_epi16(0xFFFFFFFEu, v_idx_sh1, v_u_seg);
									__m512i v_iu = _mm512_subs_epu16(v_up, v_km1_E);
									uint32_t pm  = (uint32_t)m_pruned;
									uint32_t pre = (pm & (0u - pm)) - 1u;
									if (pre) v_iu = _mm512_mask_max_epu16(v_iu, (__mmask32)pre, v_iu, _mm512_subs_epu16(v_iin_u, v_kE));
									v_i_eff = _mm512_add_epi16(v_iu, v_neginf);
								}
								__m512i v_di_e    = _mm512_max_epi16(v_d, v_i_eff);
								__m512i v_c_e     = _mm512_max_epi16(v_cd, v_di_e);
								__mmask32 m_gap   = _mm512_cmpgt_epi16_mask(v_di_e, v_cd);
								__mmask32 m_dgei  = _mm512_cmpge_epi16_mask(v_d, v_i_eff);
								__m512i v_copen   = _mm512_subs_epi16(v_cd, v_gapOE);
								__m512i v_dmE     = _mm512_subs_epi16(v_d, v_gapE);
								__m512i v_imE     = _mm512_subs_epi16(v_i_eff, v_gapE);
								__mmask32 m_dext  = _mm512_cmpge_epi16_mask(v_dmE, v_copen);
								__mmask32 m_iext  = _mm512_cmpge_epi16_mask(v_imE, v_copen);
								__m512i v_dd_B    = _mm512_max_epi16(v_copen, v_dmE);
								__m512i v_lnk_B   = _mm512_or_si512(_mm512_maskz_mov_epi16(m_dext, v_dExt),
								                                    _mm512_maskz_mov_epi16(m_iext, v_iExt));
								__m512i v_lnk_A   = _mm512_mask_blend_epi16(m_dgei, v_cFromI_all, v_cFromD_all);
								__m512i v_dd_out  = _mm512_mask_blend_epi16(m_gap, v_dd_B, v_dmE);
								__m512i v_lnk_out = _mm512_mask_blend_epi16(m_gap, v_lnk_B, v_lnk_A);
								__mmask32 ms = (__mmask32)surv;

								_mm512_mask_storeu_epi16((void *)(curCC + q), rm, _mm512_mask_blend_epi16(ms, v_neginf, v_c_e));
								_mm512_mask_storeu_epi16((void *)(curDD + q), rm, _mm512_mask_blend_epi16(ms, v_neginf, v_dd_out));
								_mm256_mask_storeu_epi8((void *)tbp, rm, _mm512_cvtepi16_epi8(_mm512_maskz_mov_epi16(ms, v_lnk_out)));

								if (surv & (1u << (rem - 1u))) {
									__m512i v_ie = _mm512_subs_epu16(v_u_seg, v_kE);
									__m512i v_sel = _mm512_permutexvar_epi16(_mm512_set1_epi16((int16_t)(rem - 1u)), v_ie);
									i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_sel), 0));
								} else {
									i_cur = (int32_t)NEG_INF_16;
								}
								npCol = col + (31u - (u32)__builtin_clz(surv));
								q += rem; tbp += rem; col += rem;
								handled = 1;
							}
						}
					}

					if (__builtin_expect(!handled, 0)) {
						i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_iin_u), 0));
						i_cur = dp_scalar_block_fallback(
							prevCC, prevDD, curCC + q, curDD + q,
							dpMask, maskTag, has_active, B, sub, tbp,
							col, prevLY, rem, gapE, gapOE, yDrop,
							baseScore, &bestRel, &bestScore,
							row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
						q += rem; tbp += rem; col += rem;
					}
				} else {
					i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm512_castsi512_si128(v_iin_u), 0));
				}
			}
			if (__builtin_expect(col < colEnd, 0)) {
				i_cur = dp_scalar_block_fallback(
					prevCC, prevDD, curCC + q, curDD + q,
					dpMask, maskTag, has_active, B, sub, tbp,
					col, prevLY, colEnd - col, gapE, gapOE, yDrop,
					baseScore, &bestRel, &bestScore,
					row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
				u32 adv = colEnd - col;
				q += adv; tbp += adv; col = colEnd;
			}
		} else {
			for (; col < colEnd; col++) {
				u32 p = col - prevLY;
				int32_t d = (int32_t)prevDD[p];
				int32_t c = c_cur;
				int32_t thresh = bestRel - yDrop;

				if (has_active && dpMask[p] == maskTag) {
					c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
					if (col == LY) LY++;
					else { i_cur = (int32_t)NEG_INF_16; curDD[q] = curCC[q] = NEG_INF_16; q++; }
					*(tbp++) = 0;
					continue;
				}
				if ((d > c) || (i_cur > c)) {
					if (d >= i_cur) { c = d; link = cFromD | iExtend | dExtend; }
					else            { c = i_cur; link = cFromI | iExtend | dExtend; }
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						if (col == LY) LY++;
						else { i_cur = (int32_t)NEG_INF_16; curDD[q] = curCC[q] = NEG_INF_16; q++; }
						*(tbp++) = 0;
						continue;
					}
					i_cur = clamp16(i_cur - gapE);
					curDD[q] = clamp16(d - gapE);
				} else {
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						if (col == LY) LY++;
						else { i_cur = (int32_t)NEG_INF_16; curDD[q] = curCC[q] = NEG_INF_16; q++; }
						*(tbp++) = 0;
						continue;
					}
					if (c >= bestRel) { bestRel = c; bestScore = baseScore + c; end1 = row; end2 = col; endIsBoundary = false; }
					if ((!trimToPeak) && (baseScore + c >= boundaryScore) && ((row == M) || (col == N))) {
						boundaryScore = baseScore + c; end1 = row; end2 = col; endIsBoundary = true;
					}
					int32_t cOpen = c - gapOE;
					d = clamp16(d - gapE);
					if (cOpen > d) { curDD[q] = clamp16(cOpen); link = cFromC; }
					else           { curDD[q] = (int16_t)d;     link = cFromC | dExtend; }
					i_cur = clamp16(i_cur - gapE);
					if (cOpen > i_cur) i_cur = clamp16(cOpen);
					else               link |= iExtend;
				}
				npCol = col;
				curCC[q] = (int16_t)c;
				q++;
				c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
				*(tbp++) = link;
			}
		}

		if (LY >= RY || LY >= colEnd)
			goto dp_finished;

		NN = ((rightSeg != NULL) && (R > 0)) ? (R - 1) : ((sgnpos)N);
		if (RY > npCol + 1) {
			RY = npCol + 1;
			q = RY - LY;
		} else {
			int32_t thresh = bestRel - yDrop;
			if (gapE > 0) {
				while ((i_cur - 31 * gapE >= thresh) && (((sgnpos)(RY + 31u)) <= NN)) {
					__m512i vc = _mm512_subs_epi16(_mm512_set1_epi16((int16_t)i_cur), v_kE);
					_mm512_storeu_si512((void *)(curCC + q), vc);
					_mm512_storeu_si512((void *)(curDD + q), _mm512_subs_epi16(vc, v_gapOE));
					_mm256_storeu_si256((__m256i *)tbp, v_cFromI_b32);
					q += 32u; tbp += 32u; RY += 32u;
					i_cur = clamp16(i_cur - 32 * gapE);
				}
			}
			while ((i_cur >= thresh) && (((sgnpos)RY) <= NN)) {
				curCC[q] = (int16_t)i_cur;
				curDD[q] = clamp16(i_cur - gapOE);
				q++;
				i_cur = clamp16(i_cur - gapE);
				*(tbp++) = cFromI;
				RY++;
			}
		}

		if (((sgnpos)RY) <= NN) {
			curCC[q] = NEG_INF_16;
			curDD[q] = NEG_INF_16;
			RY++;
		}
		if (track_env) {
			if (RY > env_max_ry) env_max_ry = RY;
			int64_t d_lo = (int64_t)row - (int64_t)RY;
			int64_t d_hi = (int64_t)row - (int64_t)LY;
			if (d_lo < env_min_reld) env_min_reld = d_lo;
			if (d_hi > env_max_reld) env_max_reld = d_hi;
		}

		int16_t* tmpCC = prevCC; prevCC = curCC; curCC = tmpCC;
		int16_t* tmpDD = prevDD; prevDD = curDD; curDD = tmpDD;
	}

#elif defined(__AVX2__)
	// Portable 16-lane AVX2 Kogge-Stone int16/uint16 DP for non-AVX-512 x86-64 CPUs
	const __m256i v_gapE       = _mm256_set1_epi16((int16_t)gapE);
	const __m256i v_gapOE      = _mm256_set1_epi16((int16_t)gapOE);
	const __m256i v_neginf     = _mm256_set1_epi16(NEG_INF_16);
	const __m256i v_15E        = _mm256_set1_epi16((int16_t)(15 * gapE));
	const __m256i v_16E        = _mm256_set1_epi16((int16_t)(16 * gapE));
	const __m256i v_cFromD_all = _mm256_set1_epi16(cFromD | iExtend | dExtend);
	const __m256i v_cFromI_all = _mm256_set1_epi16(cFromI | iExtend | dExtend);
	const __m256i v_dExt       = _mm256_set1_epi16(dExtend);
	const __m256i v_iExt       = _mm256_set1_epi16(iExtend);
	const __m128i v_cFromI_b16 = _mm_set1_epi8((char)cFromI);

	int16_t kE16[16]         __attribute__((aligned(32)));
	int16_t km1E16[16]       __attribute__((aligned(32)));
	int16_t bias_oe_kE16[16] __attribute__((aligned(32)));
	for (int k = 0; k < 16; k++) {
		kE16[k]         = (int16_t)(k * gapE);
		km1E16[k]       = (int16_t)(k > 0 ? (k - 1) * gapE : 0);
		bias_oe_kE16[k] = (int16_t)(uint16_t)(32768u - (uint32_t)gapOE + (uint32_t)(k * gapE));
	}
	const __m256i v_kE16      = _mm256_load_si256((const __m256i *)kE16);
	const __m256i v_km1_E16   = _mm256_load_si256((const __m256i *)km1E16);
	const __m256i v_bias_oe16 = _mm256_load_si256((const __m256i *)bias_oe_kE16);

	end1 = end2 = 0;
	bestScore = 0;
	boundaryScore = negInf;
	endIsBoundary = false;

	for (row = 1; row <= M; row++) {
		prevLY = LY;
		prevRY = RY;
		if (track_env) {
			env_max_row = row;
			int64_t d_hi0 = (int64_t)row - (int64_t)LY;
			if (d_hi0 > env_max_reld) env_max_reld = d_hi0;
		}

		if (__builtin_expect(bestRel > 18000, 0)) {
			int32_t delta = bestRel - 10000;
			__m256i v_delta = _mm256_set1_epi16((int16_t)delta);
			u32 pw = prevRY - prevLY, k = 0;
			for (; k + 16u <= pw; k += 16u) {
				_mm256_storeu_si256((__m256i *)(prevCC + k), _mm256_subs_epi16(_mm256_loadu_si256((const __m256i *)(prevCC + k)), v_delta));
				_mm256_storeu_si256((__m256i *)(prevDD + k), _mm256_subs_epi16(_mm256_loadu_si256((const __m256i *)(prevDD + k)), v_delta));
			}
			for (; k < pw; k++) {
				prevCC[k] = clamp16((int32_t)prevCC[k] - delta);
				prevDD[k] = clamp16((int32_t)prevDD[k] - delta);
			}
			baseScore += delta;
			bestRel   -= delta;
		}

		if (__builtin_expect(leftSeg != NULL || rightSeg != NULL, 0)) {
			update_LR_bounds(reversed, &rightSeg, &leftSeg, &rightAlign, &leftAlign,
			                 row, anchor1, anchor2, &L, &R, &LY, &RY);
			if (RY < LY) RY = LY;
			if (track_env) {
				if (RY > env_max_ry) env_max_ry = RY;
				int64_t d_lo = (int64_t)row - (int64_t)RY;
				int64_t d_hi = (int64_t)row - (int64_t)LY;
				if (d_lo < env_min_reld) env_min_reld = d_lo;
				if (d_hi > env_max_reld) env_max_reld = d_hi;
			}
		}
		u32 maskNeed = (RY >= prevLY) ? (RY - prevLY + 2u) : 2u;
		tbNeeded = (int)(RY - LY) + yDropTail;
		u32 bufNeed = (u32)tbNeeded > maskNeed ? (u32)tbNeeded : maskNeed;
		if (__builtin_expect(bufNeed + 128u > dpBuf->cap, 0)) {
			int curIs1 = (curCC == dpBuf->cc1);
			soa16_ensure(dpBuf, bufNeed);
			if (curIs1) { prevCC = dpBuf->cc0; prevDD = dpBuf->dd0; curCC = dpBuf->cc1; curDD = dpBuf->dd1; }
			else        { prevCC = dpBuf->cc1; prevDD = dpBuf->dd1; curCC = dpBuf->cc0; curDD = dpBuf->dd0; }
		}

		u32 maskTag = 0;
		if (active != NULL || alignList != NULL) {
			dpBuf->tag32++;
			if (__builtin_expect(dpBuf->tag32 == 0, 0)) {
				memset(dpBuf->mask, 0, (size_t)dpBuf->cap * sizeof(u32));
				dpBuf->tag32 = 1;
			}
			maskTag = dpBuf->tag32;
			update_active_segs(reversed, &active, &alignList, dpBuf->mask - prevLY, maskTag,
			                   row, anchor1, anchor2, LY, RY);
		}

		if (__builtin_expect(row + 1u > local_tbRowLen, 0)) {
			tbrow_needed(row + 1u);
			local_tbRow    = tbRow;
			local_tbRowLen = tbRowLen;
		}
		if ((tbp - tb->space) + tbNeeded >= tbLen) {
			if (track_env) { tls_spec_truncated = 1; goto dp_finished; }
			if (gapped_extend_inhibitTruncationReport) goto dp_finished;
			if (!reversed) fprintf(stderr, "truncating alignment ending at (" unsposCommaFmt ");", end1 + anchor1 + 1, end2 + anchor2 + 1);
			else           fprintf(stderr, "truncating alignment starting at (" unsposCommaFmt ");", anchor1 + 2 - end1, anchor2 + 2 - end2);
			fprintf(stderr, "  anchor at (" unsposCommaFmt ")\n", anchor1, anchor2);
			if (!haveReportedTruncation) {
				haveReportedTruncation = true;
				fprintf(stderr, "truncation can be reduced by using --allocate:traceback to increase traceback memory\n");
			}
			goto dp_finished;
		}
		local_tbRow[row] = (u32)((tbp - tb->space) - LY);

		u8 aCh = A[row];
		sub = allSub[aCh];
		unspos colEnd = (RY <= N + 1) ? RY : (N + 1);
		col = LY; npCol = col;
		int32_t i_cur = (int32_t)NEG_INF_16, c_cur = (int32_t)NEG_INF_16;
		u32 q = 0;
		const u32* dpMask = dpBuf->mask;
		const int has_active = (active != NULL);

		// Prepare 2x16-entry VPSHUFB tables for tls_sub32[aCh][0..31]
		uint8_t slo0[16], shi0[16], slo1[16], shi1[16];
		for (int k = 0; k < 16; k++) {
			uint16_t u0 = (uint16_t)tls_sub32[aCh][k];
			uint16_t u1 = (uint16_t)tls_sub32[aCh][k + 16];
			slo0[k] = (uint8_t)(u0 & 0xFFu); shi0[k] = (uint8_t)(u0 >> 8);
			slo1[k] = (uint8_t)(u1 & 0xFFu); shi1[k] = (uint8_t)(u1 >> 8);
		}
		const __m128i v_slo0 = _mm_loadu_si128((const __m128i *)slo0);
		const __m128i v_shi0 = _mm_loadu_si128((const __m128i *)shi0);
		const __m128i v_slo1 = _mm_loadu_si128((const __m128i *)slo1);
		const __m128i v_shi1 = _mm_loadu_si128((const __m128i *)shi1);

		while (col < colEnd) {
			u32 p = col - prevLY;
			int32_t d = (int32_t)prevDD[p], c = c_cur, thresh = bestRel - yDrop;
			if (has_active && dpMask[p] == maskTag) {
				c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
				LY++; *(tbp++) = 0; col++; continue;
			}
			if ((d > c) || (i_cur > c)) {
				if (d >= i_cur) { c = d; link = cFromD | iExtend | dExtend; }
				else            { c = i_cur; link = cFromI | iExtend | dExtend; }
				if (c < thresh) { c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]); LY++; *(tbp++) = 0; col++; continue; }
				i_cur = clamp16(i_cur - gapE); curDD[0] = clamp16(d - gapE);
			} else {
				if (c < thresh) { c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]); LY++; *(tbp++) = 0; col++; continue; }
				if (c >= bestRel) { bestRel = c; bestScore = baseScore + c; end1 = row; end2 = col; endIsBoundary = false; }
				int32_t cOpen = c - gapOE; d = clamp16(d - gapE);
				if (cOpen > d) { curDD[0] = clamp16(cOpen); link = cFromC; }
				else           { curDD[0] = (int16_t)d;     link = cFromC | dExtend; }
				i_cur = clamp16(i_cur - gapE);
				if (cOpen > i_cur) i_cur = clamp16(cOpen); else link |= iExtend;
			}
			npCol = col; curCC[0] = (int16_t)c;
			c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
			*(tbp++) = link; q = 1; col++; break;
		}

		if (col < colEnd && col > prevLY) {
			__m256i v_best   = _mm256_set1_epi16((int16_t)bestRel);
			__m256i v_thresh = _mm256_set1_epi16((int16_t)(bestRel - yDrop));
			__m256i v_iin_u  = _mm256_set1_epi16((int16_t)to_biased_u16(i_cur));
			const __m256i v_mtag = _mm256_set1_epi32((int)maskTag);

			while (col + 16u <= colEnd) {
				u32 p = col - prevLY;
				if (__builtin_expect(has_active, 0)) {
					__m256i m0 = _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(dpMask + p)), v_mtag);
					__m256i m1 = _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(dpMask + p + 8u)), v_mtag);
					if (!_mm256_testz_si256(m0, m0) || !_mm256_testz_si256(m1, m1)) goto avx2_blk_scalar;
				}
				{
					__m256i v_pcc = _mm256_loadu_si256((const __m256i *)(prevCC + p - 1));
					__m128i b16   = _mm_loadu_si128((const __m128i *)(B + col));
					__m128i idx16 = _mm_and_si128(b16, _mm_set1_epi8(31));
					__m128i is_hi = _mm_cmpgt_epi8(idx16, _mm_set1_epi8(15));
					__m128i idx_m = _mm_and_si128(idx16, _mm_set1_epi8(15));
					__m128i rlo   = _mm_blendv_epi8(_mm_shuffle_epi8(v_slo0, idx_m), _mm_shuffle_epi8(v_slo1, idx_m), is_hi);
					__m128i rhi   = _mm_blendv_epi8(_mm_shuffle_epi8(v_shi0, idx_m), _mm_shuffle_epi8(v_shi1, idx_m), is_hi);
					__m256i v_sub = _mm256_or_si256(_mm256_cvtepu8_epi16(rlo), _mm256_slli_epi16(_mm256_cvtepu8_epi16(rhi), 8));
					__m256i v_cd  = _mm256_adds_epi16(v_pcc, v_sub);
					__m256i v_d   = _mm256_loadu_si256((const __m256i *)(prevDD + p));

					// m_cand: v_cd >= v_d && v_cd >= v_thresh  <=>  !(v_d > v_cd) && !(v_thresh > v_cd)
					__m256i mc_mask = _mm256_andnot_si256(
						_mm256_or_si256(_mm256_cmpgt_epi16(v_d, v_cd), _mm256_cmpgt_epi16(v_thresh, v_cd)),
						_mm256_set1_epi16(-1));
					__m256i v_u0 = _mm256_and_si256(mc_mask, _mm256_add_epi16(v_cd, v_bias_oe16));
					__m256i v_u  = _mm256_max_epu16(v_u0, _mm256_bslli_epi128(v_u0, 2));
					v_u = _mm256_max_epu16(v_u, _mm256_bslli_epi128(v_u, 4));
					v_u = _mm256_max_epu16(v_u, _mm256_bslli_epi128(v_u, 8));
					__m256i bc7 = _mm256_unpackhi_epi64(_mm256_shufflehi_epi16(v_u, 0xFF), _mm256_shufflehi_epi16(v_u, 0xFF));
					v_u = _mm256_max_epu16(v_u, _mm256_permute2x128_si256(bc7, bc7, 0x08));

					// Shift v_u right by 1 uint16 across 128-bit lane boundary
					__m256i v_u_prev = _mm256_alignr_epi8(v_u, _mm256_permute2x128_si256(v_u, v_u, 0x08), 14);
					__m256i v_i_u    = _mm256_max_epu16(_mm256_subs_epu16(v_u_prev, v_km1_E16),
					                                    _mm256_subs_epu16(v_iin_u,  v_kE16));
					__m256i v_i      = _mm256_add_epi16(v_i_u, v_neginf);

					__m256i v_di   = _mm256_max_epi16(v_d, v_i);
					__m256i v_c    = _mm256_max_epi16(v_cd, v_di);
					int m_pruned   = _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_thresh, v_c));
					int m_best_not = _mm256_movemask_epi8(_mm256_cmpgt_epi16(v_best, v_cd)); // 0xFFFFFFFF iff all v_cd < v_best

					if (__builtin_expect(m_pruned == 0 && m_best_not == -1, 1)) {
						uint16_t u15 = (uint16_t)_mm_extract_epi16(_mm256_extracti128_si256(v_u, 1), 7);
						__m256i v_u15 = _mm256_set1_epi16((int16_t)u15);
						__m256i v_iin_next = _mm256_max_epu16(_mm256_subs_epu16(v_u15,  v_15E),
						                                      _mm256_subs_epu16(v_iin_u, v_16E));

						__m256i mgap   = _mm256_cmpgt_epi16(v_di, v_cd);
						__m256i mdgei  = _mm256_cmpgt_epi16(v_i, v_d); // 0xFFFF where i > d
						__m256i vcopen = _mm256_subs_epi16(v_cd, v_gapOE);
						__m256i vdmE   = _mm256_subs_epi16(v_d, v_gapE);
						__m256i vimE   = _mm256_subs_epi16(v_i, v_gapE);
						__m256i mdext  = _mm256_andnot_si256(_mm256_cmpgt_epi16(vcopen, vdmE), v_dExt);
						__m256i miext  = _mm256_andnot_si256(_mm256_cmpgt_epi16(vcopen, vimE), v_iExt);
						__m256i vddB   = _mm256_max_epi16(vcopen, vdmE);
						__m256i vlnkB  = _mm256_or_si256(mdext, miext);
						__m256i vlnkA  = _mm256_blendv_epi8(v_cFromD_all, v_cFromI_all, mdgei);

						_mm256_storeu_si256((__m256i *)(curCC + q), v_c);
						_mm256_storeu_si256((__m256i *)(curDD + q), _mm256_blendv_epi8(vddB, vdmE, mgap));
						__m256i vlnk16 = _mm256_blendv_epi8(vlnkB, vlnkA, mgap);
						__m256i pk8    = _mm256_packus_epi16(vlnk16, vlnk16);
						pk8 = _mm256_permute4x64_epi64(pk8, 0xD8);
						_mm_storeu_si128((__m128i *)tbp, _mm256_castsi256_si128(pk8));

						v_iin_u = v_iin_next;
						npCol = col + 15u;
						q += 16u; tbp += 16u; col += 16u;
						continue;
					}
					if (m_pruned == -1 && m_best_not == -1) {
						_mm256_storeu_si256((__m256i *)(curCC + q), v_neginf);
						_mm256_storeu_si256((__m256i *)(curDD + q), v_neginf);
						_mm_storeu_si128((__m128i *)tbp, _mm_setzero_si128());
						v_iin_u = _mm256_setzero_si256();
						q += 16u; tbp += 16u; col += 16u;
						continue;
					}
				}
			avx2_blk_scalar:
				i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm256_castsi256_si128(v_iin_u), 0));
				i_cur = dp_scalar_block_fallback(
					prevCC, prevDD, curCC + q, curDD + q,
					dpMask, maskTag, has_active, B, sub, tbp,
					col, prevLY, 16u, gapE, gapOE, yDrop,
					baseScore, &bestRel, &bestScore,
					row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
				q += 16u; tbp += 16u; col += 16u;
				v_best   = _mm256_set1_epi16((int16_t)bestRel);
				v_thresh = _mm256_set1_epi16((int16_t)(bestRel - yDrop));
				v_iin_u  = _mm256_set1_epi16((int16_t)to_biased_u16(i_cur));
			}
			i_cur = from_biased_u16((uint16_t)_mm_extract_epi16(_mm256_castsi256_si128(v_iin_u), 0));
		}
		if (col < colEnd) {
			u32 adv = colEnd - col;
			i_cur = dp_scalar_block_fallback(
				prevCC, prevDD, curCC + q, curDD + q,
				dpMask, maskTag, has_active, B, sub, tbp,
				col, prevLY, adv, gapE, gapOE, yDrop,
				baseScore, &bestRel, &bestScore,
				row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
			q += adv; tbp += adv; col = colEnd;
		}

		if (LY >= RY) goto dp_finished;
		NN = ((rightSeg != NULL) && (R > 0)) ? (R - 1) : ((sgnpos)N);
		if (RY > npCol + 1) {
			RY = npCol + 1;
			q = RY - LY;
		} else {
			int32_t thresh = bestRel - yDrop;
			if (gapE > 0) {
				while ((i_cur - 15 * gapE >= thresh) && (((sgnpos)(RY + 15u)) <= NN)) {
					__m256i vc = _mm256_subs_epi16(_mm256_set1_epi16((int16_t)i_cur), v_kE16);
					_mm256_storeu_si256((__m256i *)(curCC + q), vc);
					_mm256_storeu_si256((__m256i *)(curDD + q), _mm256_subs_epi16(vc, v_gapOE));
					_mm_storeu_si128((__m128i *)tbp, v_cFromI_b16);
					q += 16u; tbp += 16u; RY += 16u;
					i_cur = clamp16(i_cur - 16 * gapE);
				}
			}
			while ((i_cur >= thresh) && (((sgnpos)RY) <= NN)) {
				curCC[q] = (int16_t)i_cur;
				curDD[q] = clamp16(i_cur - gapOE);
				q++;
				i_cur = clamp16(i_cur - gapE);
				*(tbp++) = cFromI;
				RY++;
			}
		}
		if (((sgnpos)RY) <= NN) {
			curCC[q] = NEG_INF_16;
			curDD[q] = NEG_INF_16;
			RY++;
		}
		if (track_env) {
			if (RY > env_max_ry) env_max_ry = RY;
			int64_t d_lo = (int64_t)row - (int64_t)RY;
			int64_t d_hi = (int64_t)row - (int64_t)LY;
			if (d_lo < env_min_reld) env_min_reld = d_lo;
			if (d_hi > env_max_reld) env_max_reld = d_hi;
		}
		int16_t* tmpCC = prevCC; prevCC = curCC; curCC = tmpCC;
		int16_t* tmpDD = prevDD; prevDD = curDD; curDD = tmpDD;
	}
#elif defined(__ARM_FEATURE_SVE2)
	// Native ARMv9 512-bit SVE2 (32 x int16 lanes) Banded Smith-Waterman DP
	const svbool_t   pg16         = svptrue_b16();
	const svbool_t   pg32         = svptrue_b32();
	const svint16_t  v_gapE       = svdup_n_s16((int16_t)gapE);
	const svint16_t  v_gapOE      = svdup_n_s16((int16_t)gapOE);
	const svint16_t  v_neginf     = svdup_n_s16(NEG_INF_16);
	const svint16_t  v_zero       = svdup_n_s16(0);
	const svuint16_t v_zero_u     = svdup_n_u16(0u);
	const svuint16_t v_31E        = svdup_n_u16((uint16_t)(31 * gapE));
	const svuint16_t v_32E        = svdup_n_u16((uint16_t)(32 * gapE));
	const svint16_t  v_cFromD_all = svdup_n_s16((int16_t)(cFromD | iExtend | dExtend));
	const svint16_t  v_cFromI_all = svdup_n_s16((int16_t)(cFromI | iExtend | dExtend));
	const svint16_t  v_dExt       = svdup_n_s16((int16_t)dExtend);
	const svint16_t  v_iExt       = svdup_n_s16((int16_t)iExtend);
	const svint16_t  v_cFromI_s16 = svdup_n_s16((int16_t)cFromI);
	const svuint16_t v_lanes      = svindex_u16(0u, 1u);

	uint16_t kE_u_arr[32]         __attribute__((aligned(64)));
	int16_t  kE_s_arr[32]         __attribute__((aligned(64)));
	uint16_t km1E_arr[32]         __attribute__((aligned(64)));
	uint16_t kp1E_arr[32]         __attribute__((aligned(64)));
	uint16_t bias_oe_kE_arr[32]   __attribute__((aligned(64)));
	for (int k = 0; k < 32; k++) {
		kE_u_arr[k]       = (uint16_t)(k * gapE);
		kE_s_arr[k]       = (int16_t)(k * gapE);
		km1E_arr[k]       = (uint16_t)(k > 0 ? (k - 1) * gapE : 0);
		kp1E_arr[k]       = (uint16_t)((k + 1) * gapE);
		bias_oe_kE_arr[k] = (uint16_t)(32768u - (uint32_t)gapOE + (uint32_t)(k * gapE));
	}
	const svuint16_t v_kE_u       = svld1_u16(pg16, kE_u_arr);
	const svint16_t  v_kE_s       = svld1_s16(pg16, kE_s_arr);
	const svuint16_t v_km1_E      = svld1_u16(pg16, km1E_arr);
	const svuint16_t v_kp1_E      = svld1_u16(pg16, kp1E_arr);
	const svuint16_t v_bias_oe_kE = svld1_u16(pg16, bias_oe_kE_arr);

	end1 = end2 = 0;
	bestScore = 0;
	boundaryScore = negInf;
	endIsBoundary = false;

	for (row = 1; row <= M; row++) {
		prevLY = LY;
		prevRY = RY;
		if (track_env) {
			env_max_row = row;
			int64_t d_hi0 = (int64_t)row - (int64_t)LY;
			if (d_hi0 > env_max_reld) env_max_reld = d_hi0;
		}

		if (__builtin_expect(bestRel > 18000, 0)) {
			int32_t delta = bestRel - 10000;
			svint16_t v_delta = svdup_n_s16((int16_t)delta);
			u32 pw = prevRY - prevLY;
			u32 k = 0;
			for (; k + 32u <= pw; k += 32u) {
				svst1_s16(pg16, prevCC + k, svqsub_s16(svld1_s16(pg16, prevCC + k), v_delta));
				svst1_s16(pg16, prevDD + k, svqsub_s16(svld1_s16(pg16, prevDD + k), v_delta));
			}
			for (; k < pw; k++) {
				prevCC[k] = clamp16((int32_t)prevCC[k] - delta);
				prevDD[k] = clamp16((int32_t)prevDD[k] - delta);
			}
			baseScore += delta;
			bestRel   -= delta;
		}

		if (__builtin_expect(leftSeg != NULL || rightSeg != NULL, 0)) {
			update_LR_bounds(reversed,
			                 &rightSeg, &leftSeg, &rightAlign, &leftAlign,
			                 row, anchor1, anchor2, &L, &R, &LY, &RY);
			if (RY < LY) RY = LY;
			if (track_env) {
				if (RY > env_max_ry) env_max_ry = RY;
				int64_t d_lo = (int64_t)row - (int64_t)RY;
				int64_t d_hi = (int64_t)row - (int64_t)LY;
				if (d_lo < env_min_reld) env_min_reld = d_lo;
				if (d_hi > env_max_reld) env_max_reld = d_hi;
			}
		}

		u32 maskNeed = (RY >= prevLY) ? (RY - prevLY + 2u) : 2u;
		tbNeeded = (int)(RY - LY) + yDropTail;
		u32 bufNeed = (u32)tbNeeded > maskNeed ? (u32)tbNeeded : maskNeed;
		if (__builtin_expect(bufNeed + 128u > dpBuf->cap, 0)) {
			int curIs1 = (curCC == dpBuf->cc1);
			soa16_ensure(dpBuf, bufNeed);
			if (curIs1) { prevCC = dpBuf->cc0; prevDD = dpBuf->dd0; curCC = dpBuf->cc1; curDD = dpBuf->dd1; }
			else        { prevCC = dpBuf->cc1; prevDD = dpBuf->dd1; curCC = dpBuf->cc0; curDD = dpBuf->dd0; }
		}

		u32 maskTag = 0;
		if (__builtin_expect(active != NULL || alignList != NULL, 0)) {
			dpBuf->tag32++;
			if (__builtin_expect(dpBuf->tag32 == 0, 0)) {
				memset(dpBuf->mask, 0, (size_t)dpBuf->cap * sizeof(u32));
				dpBuf->tag32 = 1;
			}
			maskTag = dpBuf->tag32;
			update_active_segs(reversed, &active, &alignList, dpBuf->mask - prevLY, maskTag,
			                   row, anchor1, anchor2, LY, RY);
		}

		if (__builtin_expect(row + 1u > local_tbRowLen, 0)) {
			tbrow_needed(row + 1u);
			local_tbRow    = tbRow;
			local_tbRowLen = tbRowLen;
		}
		if (__builtin_expect((tbp - tb->space) + tbNeeded >= tbLen, 0)) {
			if (track_env) {
				tls_spec_truncated = 1;
				goto dp_finished;
			}
			if (gapped_extend_inhibitTruncationReport)
				goto dp_finished;
			if (!reversed)
				fprintf(stderr, "truncating alignment ending at (" unsposCommaFmt ");",
				        end1 + anchor1 + 1, end2 + anchor2 + 1);
			else
				fprintf(stderr, "truncating alignment starting at (" unsposCommaFmt ");",
				        anchor1 + 2 - end1, anchor2 + 2 - end2);
			fprintf(stderr, "  anchor at (" unsposCommaFmt ")\n", anchor1, anchor2);
			if (!haveReportedTruncation) {
				haveReportedTruncation = true;
				fprintf(stderr, "truncation can be reduced by using --allocate:traceback to increase traceback memory\n");
			}
			goto dp_finished;
		}
		local_tbRow[row] = (u32)((tbp - tb->space) - LY);

		u8 aCh = A[row];
		sub = allSub[aCh];
		unspos colEnd = (RY <= N + 1) ? RY : (N + 1);
		col = LY;
		npCol = col;
		int32_t i_cur = (int32_t)NEG_INF_16;
		int32_t c_cur = (int32_t)NEG_INF_16;
		u32 q = 0;
		const u32* dpMask = dpBuf->mask;
		const int has_active = (active != NULL);

		if (__builtin_expect(trimToPeak && (colEnd > col), 1)) {
			const svint16_t v_sub_row = svld1_s16(pg16, tls_sub32[aCh]);
			// --- Phase A: 512-bit SVE2 left-peeling ---
			if (!has_active) {
				int32_t thresh0 = bestRel - yDrop;
				u32 p0 = col - prevLY;
				if ((int32_t)prevDD[p0] < thresh0) {
					c_cur = clamp16((int32_t)prevCC[p0] + sub[B[col + 1]]);
					LY++;
					*(tbp++) = 0;
					col++;
					int found_surv = 0;
					const svint16_t v_th0 = svdup_n_s16((int16_t)thresh0);
					while (col + 32u <= colEnd) {
						u32 pk = col - prevLY;
						svint16_t  vpcc = svld1_s16(pg16, prevCC + pk - 1);
						svuint16_t vb   = svld1ub_u16(pg16, B + col);
						svint16_t  vcd  = svqadd_s16(vpcc, svtbl_s16(v_sub_row, svand_n_u16_x(pg16, vb, 31u)));
						svint16_t  vd   = svld1_s16(pg16, prevDD + pk);
						svbool_t   ps   = svcmpge_s16(pg16, svmax_s16_x(pg16, vcd, vd), v_th0);
						if (!svptest_any(pg16, ps)) {
							svst1b_s16(pg16, (int8_t *)tbp, v_zero);
							LY += 32u; tbp += 32u; col += 32u;
							if (col < colEnd)
								c_cur = clamp16((int32_t)prevCC[col - prevLY - 1u] + sub[B[col]]);
						} else {
							u32 sk = (u32)svcntp_b16(pg16, svbrkb_b_z(pg16, ps));
							if (sk > 0u) {
								svst1b_s16(svwhilelt_b16(0u, sk), (int8_t *)tbp, v_zero);
								LY += sk; tbp += sk; col += sk;
								c_cur = clamp16((int32_t)prevCC[col - prevLY - 1u] + sub[B[col]]);
							}
							found_surv = 1;
							break;
						}
					}
					if (!found_surv && col < colEnd) {
						u32 rem0 = colEnd - col;
						svbool_t prm = svwhilelt_b16(0u, rem0);
						u32 pk = col - prevLY;
						svint16_t  vpcc = svld1_s16(prm, prevCC + pk - 1);
						svuint16_t vb   = svld1ub_u16(prm, B + col);
						svint16_t  vcd  = svqadd_s16(vpcc, svtbl_s16(v_sub_row, svand_n_u16_x(prm, vb, 31u)));
						svint16_t  vd   = svsel_s16(prm, svld1_s16(prm, prevDD + pk), v_neginf);
						svbool_t   ps   = svcmpge_s16(prm, svmax_s16_x(prm, vcd, vd), v_th0);
						if (!svptest_any(prm, ps)) {
							svst1b_s16(prm, (int8_t *)tbp, v_zero);
							LY += rem0; tbp += rem0; col += rem0;
						} else {
							u32 sk = (u32)svcntp_b16(prm, svbrkb_b_z(prm, ps));
							if (sk > 0u) {
								svst1b_s16(svwhilelt_b16(0u, sk), (int8_t *)tbp, v_zero);
								LY += sk; tbp += sk; col += sk;
								c_cur = clamp16((int32_t)prevCC[col - prevLY - 1u] + sub[B[col]]);
							}
						}
					}
				}
			}
			while (col < colEnd) {
				u32 p = col - prevLY;
				int32_t d = (int32_t)prevDD[p];
				int32_t c = c_cur;
				int32_t thresh = bestRel - yDrop;

				if (has_active && dpMask[p] == maskTag) {
					c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
					LY++;
					*(tbp++) = 0;
					col++;
					continue;
				}
				if ((d > c) || (i_cur > c)) {
					if (d >= i_cur) { c = d; link = cFromD | iExtend | dExtend; }
					else            { c = i_cur; link = cFromI | iExtend | dExtend; }
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						LY++;
						*(tbp++) = 0;
						col++;
						continue;
					}
					i_cur = clamp16(i_cur - gapE);
					curDD[0] = clamp16(d - gapE);
				} else {
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						LY++;
						*(tbp++) = 0;
						col++;
						continue;
					}
					if (c >= bestRel) { bestRel = c; bestScore = baseScore + c; end1 = row; end2 = col; endIsBoundary = false; }
					int32_t cOpen = c - gapOE;
					d = clamp16(d - gapE);
					if (cOpen > d) { curDD[0] = clamp16(cOpen); link = cFromC; }
					else           { curDD[0] = (int16_t)d;     link = cFromC | dExtend; }
					i_cur = clamp16(i_cur - gapE);
					if (cOpen > i_cur) i_cur = clamp16(cOpen);
					else               link |= iExtend;
				}
				npCol = col;
				curCC[0] = (int16_t)c;
				c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
				*(tbp++) = link;
				q = 1;
				col++;
				break;
			}

			// --- Phase B + C: 32-lane ARMv9 512-bit SVE2 Kogge-Stone Banded DP ---
			if (col < colEnd && col > prevLY) {
				const svuint32_t v_mtag = svdup_n_u32(maskTag);
				svint16_t  v_best   = svdup_n_s16((int16_t)bestRel);
				svint16_t  v_thresh = svdup_n_s16((int16_t)(bestRel - yDrop));
				svuint16_t v_iin_u  = svdup_n_u16(to_biased_u16(i_cur));

				while (col + 32u <= colEnd) {
					u32 p = col - prevLY;

					if (__builtin_expect(has_active, 0)) {
						svbool_t m0 = svcmpeq_u32(pg32, svld1_u32(pg32, dpMask + p),       v_mtag);
						svbool_t m1 = svcmpeq_u32(pg32, svld1_u32(pg32, dpMask + p + 16u), v_mtag);
						if (__builtin_expect(svptest_any(pg32, svorr_b_z(pg32, m0, m1)), 0)) {
							i_cur = from_biased_u16(svlastb_u16(pg16, v_iin_u));
							i_cur = dp_scalar_block_fallback(
								prevCC, prevDD, curCC + q, curDD + q,
								dpMask, maskTag, 1, B, sub, tbp,
								col, prevLY, 32u, gapE, gapOE, yDrop,
								baseScore, &bestRel, &bestScore,
								row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
							q += 32u; tbp += 32u; col += 32u;
							v_best   = svdup_n_s16((int16_t)bestRel);
							v_thresh = svdup_n_s16((int16_t)(bestRel - yDrop));
							v_iin_u  = svdup_n_u16(to_biased_u16(i_cur));
							continue;
						}
					}

					// 1. Diagonal scores + prevDD
					svint16_t  v_pcc = svld1_s16(pg16, prevCC + p - 1);
					svuint16_t v_b   = svld1ub_u16(pg16, B + col);
					svint16_t  v_sub = svtbl_s16(v_sub_row, svand_n_u16_x(pg16, v_b, 31u));
					svint16_t  v_cd  = svqadd_s16(v_pcc, v_sub);
					svint16_t  v_d   = svld1_s16(pg16, prevDD + p);

					// 2. Unbroken biased-uint16 5-step SVE2 Kogge-Stone (pure svext + svmax!)
					svbool_t   p_cand = svand_b_z(pg16, svcmpge_s16(pg16, v_cd, v_d), svcmpge_s16(pg16, v_cd, v_thresh));
					svuint16_t v_u0   = svadd_u16_z(p_cand, svreinterpret_u16_s16(v_cd), v_bias_oe_kE);
					svuint16_t v_u    = svmax_u16_x(pg16, v_u0, svext_u16(v_zero_u, v_u0, 31));
					v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 30));
					v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 28));
					v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 24));
					v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 16));

					// 3. Combine with incoming v_iin_u
					svuint16_t v_u_prev     = svext_u16(v_zero_u, v_u, 31);
					svuint16_t v_i_u        = svmax_u16_x(pg16, svqsub_u16(v_u_prev, v_km1_E), svqsub_u16(v_iin_u, v_kE_u));
					svint16_t  v_i          = svadd_s16_x(pg16, svreinterpret_s16_u16(v_i_u), v_neginf);
					svuint16_t v_u31        = svdup_n_u16(svlastb_u16(pg16, v_u));
					svuint16_t v_iin_u_next = svmax_u16_x(pg16, svqsub_u16(v_u31, v_31E), svqsub_u16(v_iin_u, v_32E));

					svint16_t  v_di     = svmax_s16_x(pg16, v_d, v_i);
					svint16_t  v_c      = svmax_s16_x(pg16, v_cd, v_di);
					svbool_t   p_best   = svcmpge_s16(pg16, v_cd, v_best);
					svbool_t   p_pruned = svcmplt_s16(pg16, v_c, v_thresh);
					int any_best   = svptest_any(pg16, p_best);
					int any_pruned = svptest_any(pg16, p_pruned);

					if (__builtin_expect(!any_best && !any_pruned, 1)) {
						// FAST PATH (~93% of all blocks)
						svbool_t  p_gap   = svcmpgt_s16(pg16, v_di, v_cd);
						svbool_t  p_dgei  = svcmpge_s16(pg16, v_d, v_i);
						svint16_t v_copen = svqsub_s16(v_cd, v_gapOE);
						svint16_t v_dmE   = svqsub_s16(v_d, v_gapE);
						svint16_t v_imE   = svqsub_s16(v_i, v_gapE);
						svbool_t  p_dext  = svcmpge_s16(pg16, v_dmE, v_copen);
						svbool_t  p_iext  = svcmpge_s16(pg16, v_imE, v_copen);
						svint16_t v_dd_B  = svmax_s16_x(pg16, v_copen, v_dmE);
						svint16_t v_lnk_B = svorr_s16_x(pg16, svsel_s16(p_dext, v_dExt, v_zero),
						                                      svsel_s16(p_iext, v_iExt, v_zero));
						svint16_t v_lnk_A = svsel_s16(p_dgei, v_cFromD_all, v_cFromI_all);

						svst1_s16(pg16, curCC + q, v_c);
						svst1_s16(pg16, curDD + q, svsel_s16(p_gap, v_dmE, v_dd_B));
						svst1b_s16(pg16, (int8_t *)tbp, svsel_s16(p_gap, v_lnk_A, v_lnk_B));

						v_iin_u = v_iin_u_next;
						npCol = col + 31u;
						q += 32u; tbp += 32u; col += 32u;
						continue;
					}

					if (!any_best) {
						svbool_t p_surv = svnot_b_z(pg16, p_pruned);
						if (!svptest_any(pg16, p_surv)) {
							// All 32 cells pruned
							svst1_s16(pg16, curCC + q, v_neginf);
							svst1_s16(pg16, curDD + q, v_neginf);
							svst1b_s16(pg16, (int8_t *)tbp, v_zero);
							v_iin_u = v_zero_u;
							q += 32u; tbp += 32u; col += 32u;
							continue;
						}
						svbool_t p_pref = svbrkb_b_z(pg16, p_pruned);
						if (!svptest_any(pg16, svbic_b_z(pg16, p_surv, p_pref))) {
							// Contiguous surviving prefix [0..k-1] followed by pruned [k..31] (band right edge!)
							svbool_t  p_gap   = svcmpgt_s16(pg16, v_di, v_cd);
							svbool_t  p_dgei  = svcmpge_s16(pg16, v_d, v_i);
							svint16_t v_copen = svqsub_s16(v_cd, v_gapOE);
							svint16_t v_dmE   = svqsub_s16(v_d, v_gapE);
							svint16_t v_imE   = svqsub_s16(v_i, v_gapE);
							svbool_t  p_dext  = svcmpge_s16(pg16, v_dmE, v_copen);
							svbool_t  p_iext  = svcmpge_s16(pg16, v_imE, v_copen);
							svint16_t v_dd_B  = svmax_s16_x(pg16, v_copen, v_dmE);
							svint16_t v_lnk_B = svorr_s16_x(pg16, svsel_s16(p_dext, v_dExt, v_zero),
							                                      svsel_s16(p_iext, v_iExt, v_zero));
							svint16_t v_lnk_A = svsel_s16(p_dgei, v_cFromD_all, v_cFromI_all);
							svint16_t v_dd_o  = svsel_s16(p_gap, v_dmE, v_dd_B);
							svint16_t v_lnk_o = svsel_s16(p_gap, v_lnk_A, v_lnk_B);

							svst1_s16(pg16, curCC + q, svsel_s16(p_pref, v_c, v_neginf));
							svst1_s16(pg16, curDD + q, svsel_s16(p_pref, v_dd_o, v_neginf));
							svst1b_s16(pg16, (int8_t *)tbp, svsel_s16(p_pref, v_lnk_o, v_zero));

							v_iin_u = v_zero_u;
							npCol = col + (u32)svcntp_b16(pg16, p_pref) - 1u;
							q += 32u; tbp += 32u; col += 32u;
							continue;
						}
					} else if (!any_pruned) {
						// Peak update with no pruning under old thresh -> check if still zero pruning under new bestRel
						svbool_t p_gap = svcmpgt_s16(pg16, v_di, v_cd);
						svbool_t p_upd = svand_b_z(pg16, svnot_b_z(pg16, p_gap), p_best);
						int ok_vec = 1;
						int32_t new_best = bestRel;
						int has_upd = svptest_any(pg16, p_upd);
						if (has_upd) {
							new_best = (int32_t)svmaxv_s16(p_upd, v_cd);
							if (svptest_any(pg16, svcmplt_n_s16(pg16, v_c, (int16_t)(new_best - yDrop))))
								ok_vec = 0;
						}
						if (__builtin_expect(ok_vec, 1)) {
							if (has_upd) {
								svbool_t p_eq = svand_b_z(pg16, p_upd, svcmpeq_n_s16(pg16, v_cd, (int16_t)new_best));
								bestRel       = new_best;
								bestScore     = baseScore + new_best;
								end1          = row;
								end2          = col + (unspos)svlastb_u16(p_eq, v_lanes);
								endIsBoundary = false;
								v_best        = svdup_n_s16((int16_t)new_best);
								v_thresh      = svdup_n_s16((int16_t)(new_best - yDrop));
							}
							svbool_t  p_dgei  = svcmpge_s16(pg16, v_d, v_i);
							svint16_t v_copen = svqsub_s16(v_cd, v_gapOE);
							svint16_t v_dmE   = svqsub_s16(v_d, v_gapE);
							svint16_t v_imE   = svqsub_s16(v_i, v_gapE);
							svbool_t  p_dext  = svcmpge_s16(pg16, v_dmE, v_copen);
							svbool_t  p_iext  = svcmpge_s16(pg16, v_imE, v_copen);
							svint16_t v_dd_B  = svmax_s16_x(pg16, v_copen, v_dmE);
							svint16_t v_lnk_B = svorr_s16_x(pg16, svsel_s16(p_dext, v_dExt, v_zero),
							                                      svsel_s16(p_iext, v_iExt, v_zero));
							svint16_t v_lnk_A = svsel_s16(p_dgei, v_cFromD_all, v_cFromI_all);

							svst1_s16(pg16, curCC + q, v_c);
							svst1_s16(pg16, curDD + q, svsel_s16(p_gap, v_dmE, v_dd_B));
							svst1b_s16(pg16, (int8_t *)tbp, svsel_s16(p_gap, v_lnk_A, v_lnk_B));

							v_iin_u = v_iin_u_next;
							npCol = col + 31u;
							q += 32u; tbp += 32u; col += 32u;
							continue;
						}
					}

					// Cold fallback (<0.5%: non-contiguous holes or simultaneous best+prune)
					i_cur = from_biased_u16(svlastb_u16(pg16, v_iin_u));
					i_cur = dp_scalar_block_fallback(
						prevCC, prevDD, curCC + q, curDD + q,
						dpMask, maskTag, 0, B, sub, tbp,
						col, prevLY, 32u, gapE, gapOE, yDrop,
						baseScore, &bestRel, &bestScore,
						row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
					q += 32u; tbp += 32u; col += 32u;
					v_best   = svdup_n_s16((int16_t)bestRel);
					v_thresh = svdup_n_s16((int16_t)(bestRel - yDrop));
					v_iin_u  = svdup_n_u16(to_biased_u16(i_cur));
				}

				// --- Phase C: Predicated SVE2 tail (1..31 columns) ---
				u32 rem = colEnd - col;
				i_cur = from_biased_u16(svlastb_u16(pg16, v_iin_u));
				if (rem > 0u) {
					int handled = 0;
					if (__builtin_expect(!has_active, 1)) {
						u32 p = col - prevLY;
						svbool_t prm = svwhilelt_b16(0u, rem);
						svint16_t  v_pcc = svld1_s16(prm, prevCC + p - 1);
						svuint16_t v_b   = svld1ub_u16(prm, B + col);
						svint16_t  v_sub = svtbl_s16(v_sub_row, svand_n_u16_x(prm, v_b, 31u));
						svint16_t  v_cd  = svqadd_s16(v_pcc, v_sub);
						svint16_t  v_d   = svsel_s16(prm, svld1_s16(prm, prevDD + p), v_neginf);

						svbool_t   p_cand = svand_b_z(prm, svcmpge_s16(prm, v_cd, v_d), svcmpge_s16(prm, v_cd, v_thresh));
						svuint16_t v_u0   = svadd_u16_z(p_cand, svreinterpret_u16_s16(v_cd), v_bias_oe_kE);
						svuint16_t v_u    = svmax_u16_x(pg16, v_u0, svext_u16(v_zero_u, v_u0, 31));
						v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 30));
						v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 28));
						v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 24));
						v_u = svmax_u16_x(pg16, v_u, svext_u16(v_zero_u, v_u, 16));

						svuint16_t v_u_prev = svext_u16(v_zero_u, v_u, 31);
						svuint16_t v_i_u    = svmax_u16_x(pg16, svqsub_u16(v_u_prev, v_km1_E), svqsub_u16(v_iin_u, v_kE_u));
						svint16_t  v_i      = svadd_s16_x(pg16, svreinterpret_s16_u16(v_i_u), v_neginf);
						svint16_t  v_di     = svmax_s16_x(prm, v_d, v_i);
						svint16_t  v_c      = svmax_s16_x(prm, v_cd, v_di);

						if (!svptest_any(prm, svcmpge_s16(prm, v_cd, v_best)) &&
						    !svptest_any(prm, svcmplt_s16(prm, v_c, v_thresh))) {
							svbool_t  p_gap   = svcmpgt_s16(prm, v_di, v_cd);
							svbool_t  p_dgei  = svcmpge_s16(prm, v_d, v_i);
							svint16_t v_copen = svqsub_s16(v_cd, v_gapOE);
							svint16_t v_dmE   = svqsub_s16(v_d, v_gapE);
							svint16_t v_imE   = svqsub_s16(v_i, v_gapE);
							svbool_t  p_dext  = svcmpge_s16(prm, v_dmE, v_copen);
							svbool_t  p_iext  = svcmpge_s16(prm, v_imE, v_copen);
							svint16_t v_dd_B  = svmax_s16_x(prm, v_copen, v_dmE);
							svint16_t v_lnk_B = svorr_s16_x(prm, svsel_s16(p_dext, v_dExt, v_zero),
							                                     svsel_s16(p_iext, v_iExt, v_zero));
							svint16_t v_lnk_A = svsel_s16(p_dgei, v_cFromD_all, v_cFromI_all);

							svst1_s16(prm, curCC + q, v_c);
							svst1_s16(prm, curDD + q, svsel_s16(p_gap, v_dmE, v_dd_B));
							svst1b_s16(prm, (int8_t *)tbp, svsel_s16(p_gap, v_lnk_A, v_lnk_B));

							svuint16_t v_i_exit = svmax_u16_x(pg16, svqsub_u16(v_u, v_kE_u), svqsub_u16(v_iin_u, v_kp1_E));
							i_cur = from_biased_u16(svlastb_u16(prm, v_i_exit));
							npCol = col + rem - 1u;
							q += rem; tbp += rem; col += rem;
							handled = 1;
						}
					}
					if (!handled) {
						i_cur = dp_scalar_block_fallback(
							prevCC, prevDD, curCC + q, curDD + q,
							dpMask, maskTag, has_active, B, sub, tbp,
							col, prevLY, rem, gapE, gapOE, yDrop,
							baseScore, &bestRel, &bestScore,
							row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
						q += rem; tbp += rem; col += rem;
					}
				}
			}
			if (__builtin_expect(col < colEnd, 0)) {
				i_cur = dp_scalar_block_fallback(
					prevCC, prevDD, curCC + q, curDD + q,
					dpMask, maskTag, has_active, B, sub, tbp,
					col, prevLY, colEnd - col, gapE, gapOE, yDrop,
					baseScore, &bestRel, &bestScore,
					row, &end1, &end2, &endIsBoundary, &npCol, i_cur);
				u32 adv = colEnd - col;
				q += adv; tbp += adv; col = colEnd;
			}
		} else {
			for (; col < colEnd; col++) {
				u32 p = col - prevLY;
				int32_t d = (int32_t)prevDD[p];
				int32_t c = c_cur;
				int32_t thresh = bestRel - yDrop;

				if (has_active && dpMask[p] == maskTag) {
					c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
					if (col == LY) LY++;
					else { i_cur = (int32_t)NEG_INF_16; curDD[q] = curCC[q] = NEG_INF_16; q++; }
					*(tbp++) = 0;
					continue;
				}
				if ((d > c) || (i_cur > c)) {
					if (d >= i_cur) { c = d; link = cFromD | iExtend | dExtend; }
					else            { c = i_cur; link = cFromI | iExtend | dExtend; }
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						if (col == LY) LY++;
						else { i_cur = (int32_t)NEG_INF_16; curDD[q] = curCC[q] = NEG_INF_16; q++; }
						*(tbp++) = 0;
						continue;
					}
					i_cur = clamp16(i_cur - gapE);
					curDD[q] = clamp16(d - gapE);
				} else {
					if (c < thresh) {
						c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
						if (col == LY) LY++;
						else { i_cur = (int32_t)NEG_INF_16; curDD[q] = curCC[q] = NEG_INF_16; q++; }
						*(tbp++) = 0;
						continue;
					}
					if (c >= bestRel) { bestRel = c; bestScore = baseScore + c; end1 = row; end2 = col; endIsBoundary = false; }
					if ((!trimToPeak) && (baseScore + c >= boundaryScore) && ((row == M) || (col == N))) {
						boundaryScore = baseScore + c; end1 = row; end2 = col; endIsBoundary = true;
					}
					int32_t cOpen = c - gapOE;
					d = clamp16(d - gapE);
					if (cOpen > d) { curDD[q] = clamp16(cOpen); link = cFromC; }
					else           { curDD[q] = (int16_t)d;     link = cFromC | dExtend; }
					i_cur = clamp16(i_cur - gapE);
					if (cOpen > i_cur) i_cur = clamp16(cOpen);
					else               link |= iExtend;
				}
				npCol = col;
				curCC[q] = (int16_t)c;
				q++;
				c_cur = clamp16((int32_t)prevCC[p] + sub[B[col + 1]]);
				*(tbp++) = link;
			}
		}

		if (LY >= RY || LY >= colEnd)
			goto dp_finished;

		NN = ((rightSeg != NULL) && (R > 0)) ? (R - 1) : ((sgnpos)N);
		if (RY > npCol + 1) {
			RY = npCol + 1;
			q = RY - LY;
		} else {
			int32_t thresh = bestRel - yDrop;
			if (gapE > 0) {
				while ((i_cur - 31 * gapE >= thresh) && (((sgnpos)(RY + 31u)) <= NN)) {
					svint16_t vc = svqsub_s16(svdup_n_s16((int16_t)i_cur), v_kE_s);
					svst1_s16(pg16, curCC + q, vc);
					svst1_s16(pg16, curDD + q, svqsub_s16(vc, v_gapOE));
					svst1b_s16(pg16, (int8_t *)tbp, v_cFromI_s16);
					q += 32u; tbp += 32u; RY += 32u;
					i_cur = clamp16(i_cur - 32 * gapE);
				}
			}
			while ((i_cur >= thresh) && (((sgnpos)RY) <= NN)) {
				curCC[q] = (int16_t)i_cur;
				curDD[q] = clamp16(i_cur - gapOE);
				q++;
				i_cur = clamp16(i_cur - gapE);
				*(tbp++) = cFromI;
				RY++;
			}
		}

		if (((sgnpos)RY) <= NN) {
			curCC[q] = NEG_INF_16;
			curDD[q] = NEG_INF_16;
			RY++;
		}
		if (track_env) {
			if (RY > env_max_ry) env_max_ry = RY;
			int64_t d_lo = (int64_t)row - (int64_t)RY;
			int64_t d_hi = (int64_t)row - (int64_t)LY;
			if (d_lo < env_min_reld) env_min_reld = d_lo;
			if (d_hi > env_max_reld) env_max_reld = d_hi;
		}

		int16_t* tmpCC = prevCC; prevCC = curCC; curCC = tmpCC;
		int16_t* tmpDD = prevDD; prevDD = curDD; curDD = tmpDD;
	}
#endif // __AVX512BW__ / __AVX2__ / __ARM_FEATURE_SVE2

dp_finished:
	if (track_env) {
		tls_env_max_row  = env_max_row;
		tls_env_max_ry   = env_max_ry;
		tls_env_min_reld = env_min_reld;
		tls_env_max_reld = env_max_reld;
	}
	*(_end1) = row = end1;
	*(_end2) = col = end2;

	{
		const u8* tbSpace = tb->space;
		u8  runOp  = 0xFFu;
		u32 runLen = 0u;
		for (prevOp = 0; (row >= 1) || (col > 0); prevOp = op) {
			link = tbSpace[local_tbRow[row] + col];
			op = link & cidBits;
			if ((prevOp == cFromI) && ((link & iExtend) != 0)) op = cFromI;
			if ((prevOp == cFromD) && ((link & dExtend) != 0)) op = cFromD;
			u8 curOp;
			if      (op == cFromI) {         col--; curOp = cFromI; }
			else if (op == cFromD) { row--;         curOp = cFromD; }
			else                   { row--;  col--; curOp = 0;      }
			if (curOp == runOp) {
				runLen++;
			} else {
				if (runLen > 0u) {
					if      (runOp == cFromI) edit_script_ins(script, runLen);
					else if (runOp == cFromD) edit_script_del(script, runLen);
					else                      edit_script_sub(script, runLen);
				}
				runOp  = curOp;
				runLen = 1u;
			}
		}
		if (runLen > 0u) {
			if      (runOp == cFromI) edit_script_ins(script, runLen);
			else if (runOp == cFromD) edit_script_del(script, runLen);
			else                      edit_script_sub(script, runLen);
		}
	}

	filter_active_segs(&active, 2);

	if (endIsBoundary) return boundaryScore;
	else               return bestScore;
#endif // AVX512BW || AVX2
	}

//----------
//
// dp_ready--
//	Allocate the dynamic-programming "sweep row" array, and ensure that the
//	first n elements exist and have been initialized.
//
//----------
//
// Arguments:
//	dpMatrix*	dynProg:	The current sweep array.
//	unspos		needed:		The number of elements required.
//
// Returns:
//  nothing;  the contents of dynProg are (potentially) modified by adding
//	enough empty cells to satisfy the number needed
//
//----------

static void dp_ready
   (dpMatrix*	dynProg,
	unspos		needed)
	{
	u32			oldLen;
	int			added;

	if (dynProg == NULL)
		suicide ("dp_ready called with NULL pointer");

	if (needed > 0xFFFFFFFF)
		suicidef ("in dp_ready, number of DP cells needed exceeds limit\n"
		          "  " unsposFmt " cells requested", needed);

	// make sure that there's room for n cells

	if (dynProg->p == NULL)
		{
		oldLen = 0;
		dynProg->len = needed + 1000;
		dynProg->p = malloc_or_die ("dp_ready", dynProg->len * sizeof(dpCell));
		}
	else
		{
		oldLen = dynProg->len;
		if (needed > oldLen)
			{
			dynProg->len = needed + dynProg->len/16 + 1000;
			dynProg->p = realloc_or_die ("dp_ready", dynProg->p,
			                             dynProg->len * sizeof(dpCell));
			}
		}

	// 0..oldLen-1 are already in use, but zero the rest to clear their mask
	// fields

	added = dynProg->len - oldLen;
	if (added > 0)
		memset (dynProg->p + oldLen, 0, sizeof(dynProg->p[0])*added);

	gapped_extend_max_stat (maxDpColumns, needed);
	}

//----------
//
// msp_left_right--
//	Given MSP m, we search obi, the list of alignments ordered by beginning
//	point (in vertical/seq1), to find the alignments and their contained
//	segments (gap-free pieces) that are the closest to the left and right of
//	the MSP's anchor-point.
//
//----------
//
// Arguments:
//	galign*	obi:	The list of (previously computed) alignments, ordered by
//					.. increasing beginning point.  This may be NULL.
//	galign*	m:		The MSP to check against the list.
//
// Returns:
//	false if the anchor-point is in an already-computed alignment;  true
//	otherwise;  actual result values (the segment pointers) are deposited in
//	the MSP.
//
//----------

static int msp_left_right
   (galign*	obi,
	galign*	m)
	{
	unspos	pos1 = m->pos1;
	unspos	pos2 = m->pos2;
	unspos	right,  left;
	galign* mRight, *mLeft;
	aliseg* bRight, *bLeft;
	aliseg* bp;
	sgnpos	x;

	right  = left  = seqposInfinity;
	mRight = mLeft = NULL;
	bRight = bLeft = NULL;

	if (__builtin_expect(tls_sp_idx.active, 1))
		{
		SpatialAlignIdx* sp = &tls_sp_idx;
		u32 b = (u32)(pos1 >> SP_BIN_SHIFT);
		if (b >= sp->n_bins) b = sp->n_bins - 1u;
		for (u32 idx = sp->ov_head[b]; idx != UINT32_MAX; idx = sp->ov_nodes[idx].next)
			{
			galign* cand = sp->ov_nodes[idx].m;
			if (cand->pos1 > pos1 || cand->end1 < pos1) continue;
			bp = find_first_seg_ge (cand, pos1);
			if (bp == NULL) continue;
			if (bp->type == horzSeg)
				suicide ("msp_left_right: cannot be horizontal");
			if (bp->type == diagSeg)
				x = signed_difference (bp->b2, pos2) + signed_difference (pos1, bp->b1);
			else
				x = signed_difference (bp->b2, pos2);
			if (x == 0) return false;
			if (x > 0)
				{
				unspos ux = (unspos) x;
				if (ux < right || (ux == right && mRight != NULL && precedes_in_obi(cand, mRight)))
					{ right = ux;  mRight = cand;  bRight = bp; }
				}
			else
				{
				unspos ux = (unspos) (-x);
				if (ux < left || (ux == left && mLeft != NULL && precedes_in_obi(cand, mLeft)))
					{ left = ux;  mLeft = cand;  bLeft = bp; }
				}
			}
		m->rightAlign1 = m->rightAlign2 = mRight;
		m->rightSeg1   = m->rightSeg2   = bRight;
		m->leftAlign1  = m->leftAlign2  = mLeft;
		m->leftSeg1    = m->leftSeg2    = bLeft;
		return true;
		}

	// process all alignments in the obi that overlap (along vertical axis)
	// m's anchor point

	for ( ; (obi!=NULL)&&(obi->pos1<=pos1) ; obi=obi->next)
		{
		if (obi->end1 < pos1)
			continue;

		// invariant: obi->pos1 <= pos1 <= obi->end1

		bp = find_first_seg_ge (obi, pos1);
		if (bp == NULL)
			continue;

		// invariant: bp is the first segment (in this alignment) that
		// intersects the line y=pos1

		if (bp->type == horzSeg)
			suicide ("msp_left_right: cannot be horizontal");

		if (bp->type == diagSeg)
			x = signed_difference (bp->b2, pos2)		// x is how far to the
			  + signed_difference (pos1,   bp->b1);		// .. right of m the
		else // (bp->type == vertSeg)					// .. segment is, along
			x = signed_difference (bp->b2, pos2);		// .. the line y=pos1

		if (x == 0)
			return false;

		if ((x > 0) && ((unspos) x < right))
			{ // a new closest segment to the right
			right  = (unspos) x;
			mRight = obi;
			bRight = bp;
			}
		else if ((x < 0) && ((unspos) -x < left))
			{ // a new closest segment to the left
			left  = (unspos) -x;
			mLeft = obi;
			bLeft = bp;
			}
		}

	m->rightAlign1 = m->rightAlign2 = mRight;
	m->rightSeg1   = m->rightSeg2   = bRight;
	m->leftAlign1  = m->leftAlign2  = mLeft;
	m->leftSeg1    = m->leftSeg2    = bLeft;

	return true;
	}

//----------
//
// get_above_below--
//	In preparation for extending the anchor-point of an MSP, find the closest
//	alignment ending below the anchor-point and the closest alignment starting
//	above the anchor-point.
//
//----------
//
// Arguments:
//	alignio*	io:		io->anchor1 is the anchor's vertical/seq1 position;
//						this routine fills in io->belowList and io->aboveList
//	galign*		obi:	The list of (previously computed) alignments, ordered by
//						.. increasing beginning point.  This may be NULL.
//	galign*		oed:	The list of (previously computed) alignments, ordered by
//						.. decreasing ending point.  This  may be NULL.
//
// Returns:
//	nothing;  values are written to io->belowList and io->aboveList.
//
//----------

static void get_above_below
   (alignio*	io,
	galign*		obi,
	galign*		oed)
	{
	unspos		pos1 = io->anchor1;
	galign*		mp;

	if (__builtin_expect(tls_sp_idx.active, 1))
		{
		SpatialAlignIdx* sp = &tls_sp_idx;
		u32 b = (u32)(pos1 >> SP_BIN_SHIFT);
		if (b >= sp->n_bins) b = sp->n_bins - 1u;

		mp = sp->oed_first[b];
		if (mp != NULL)
			{
			while (mp != NULL && mp->end1 >= pos1) mp = mp->prev;
			}
		else
			{
			int pb = (b > 0u)? sp_prev_set_bit (sp->oed_bm, b - 1u) : -1;
			mp = (pb >= 0)? sp->oed_first[pb] : NULL;
			}
		io->belowList = mp;

		mp = sp->obi_first[b];
		if (mp != NULL)
			{
			while (mp != NULL && mp->pos1 <= pos1) mp = mp->next;
			}
		else
			{
			int nb = sp_next_set_bit (sp->obi_bm, sp->bm_words, b + 1u);
			mp = (nb >= 0)? sp->obi_first[nb] : NULL;
			}
		io->aboveList = mp;
		return;
		}

	for (mp=oed ; mp!=NULL ; mp=mp->prev)
		{ if (mp->end1 < pos1) break; }
	io->belowList = mp;

	for (mp=obi ; mp!=NULL ; mp=mp->next)
		{ if (mp->pos1 > pos1) break; }
	io->aboveList = mp;
	}

//----------
//
// align_left_right--
//	Given a new alignment, determine the alignments and their segments that are
//	the closest in either horizontal direction at both ends of the alignment.
//
//----------
//
// Arguments:
//	galign*	obi:	The list of (previously computed) alignments, ordered by
//					.. increasing beginning point.  This may be NULL.
//	galign*	m:		The alignment to check.
//
// Returns:
//	(nothing)
//
//----------

static void align_left_right
   (galign*	obi,
	galign*	m)
	{
	unspos	pos1 = m->pos1, pos2 = m->pos2;
	unspos	end1 = m->end1, end2 = m->end2;
	unspos	rightOfBottom,  rightOfTop,   leftOfBottom,   leftOfTop;
	galign*	mRightOfBottom, *mRightOfTop, *mLeftOfBottom, *mLeftOfTop;
	aliseg*	bRightOfBottom, *bRightOfTop, *bLeftOfBottom, *bLeftOfTop;
	aliseg*	bp;
	sgnpos	x;

	rightOfBottom  = rightOfTop    = leftOfBottom  = leftOfTop  = seqposInfinity;
	mRightOfBottom = mLeftOfBottom = mRightOfTop   = mLeftOfTop = NULL;
	bRightOfBottom = bRightOfTop   = bLeftOfBottom = bLeftOfTop = NULL;

	if (__builtin_expect(tls_sp_idx.active, 1))
		{
		SpatialAlignIdx* sp = &tls_sp_idx;
		u32 b_lo = (u32)(pos1 >> SP_BIN_SHIFT);
		u32 b_hi = (u32)(end1 >> SP_BIN_SHIFT);
		if (b_lo >= sp->n_bins) b_lo = sp->n_bins - 1u;
		if (b_hi >= sp->n_bins) b_hi = sp->n_bins - 1u;
		u32 vt = ++sp->visit_clock;
		if (__builtin_expect(vt == 0u, 0)) vt = ++sp->visit_clock;

		for (u32 b = b_lo; b <= b_hi; b++)
			{
			for (u32 idx = sp->ov_head[b]; idx != UINT32_MAX; idx = sp->ov_nodes[idx].next)
				{
				galign* cand = sp->ov_nodes[idx].m;
				if (b_hi > b_lo)
					{
					if (cand->visitTag == vt) continue;
					cand->visitTag = vt;
					}
				if (cand->pos1 > end1 || cand->end1 < pos1) continue;

				bp = find_first_seg_ge (cand, pos1);
				if (bp != NULL && bp->b1 <= pos1)
					{
					if (bp->type == diagSeg)
						x = signed_difference (bp->b2, pos2) + signed_difference (pos1, bp->b1);
					else
						x = signed_difference (bp->b2, pos2);
					if (x > 0)
						{
						unspos ux = (unspos) x;
						if (ux < rightOfBottom || (ux == rightOfBottom && mRightOfBottom != NULL && precedes_in_obi(cand, mRightOfBottom)))
							{ rightOfBottom = ux;  mRightOfBottom = cand;  bRightOfBottom = bp; }
						}
					else if (x < 0)
						{
						unspos ux = (unspos) (-x);
						if (ux < leftOfBottom || (ux == leftOfBottom && mLeftOfBottom != NULL && precedes_in_obi(cand, mLeftOfBottom)))
							{ leftOfBottom = ux;  mLeftOfBottom = cand;  bLeftOfBottom = bp; }
						}
					}

				bp = find_first_seg_ge (cand, end1);
				if (bp != NULL && bp->type != horzSeg && bp->e1 >= end1)
					{
					if (bp->type == diagSeg)
						x = signed_difference (bp->b2, end2) + signed_difference (end1, bp->b1);
					else
						x = signed_difference (bp->b2, end2);
					if (x > 0)
						{
						unspos ux = (unspos) x;
						if (ux < rightOfTop || (ux == rightOfTop && mRightOfTop != NULL && precedes_in_obi(cand, mRightOfTop)))
							{ rightOfTop = ux;  mRightOfTop = cand;  bRightOfTop = bp; }
						}
					else if (x < 0)
						{
						unspos ux = (unspos) (-x);
						if (ux < leftOfTop || (ux == leftOfTop && mLeftOfTop != NULL && precedes_in_obi(cand, mLeftOfTop)))
							{ leftOfTop = ux;  mLeftOfTop = cand;  bLeftOfTop = bp; }
						}
					}
				}
			}

		m->rightAlign1 = mRightOfBottom;
		m->rightSeg1   = bRightOfBottom;
		m->rightAlign2 = mRightOfTop;
		m->rightSeg2   = bRightOfTop;
		m->leftAlign1  = mLeftOfBottom;
		m->leftSeg1    = bLeftOfBottom;
		m->leftAlign2  = mLeftOfTop;
		m->leftSeg2    = bLeftOfTop;
		return;
		}

	for ( ; obi!=NULL ; obi=obi->next)
		{
		if ((obi->pos1 > end1) || (obi->end1 < pos1))
			continue;

		// invariant: obi->pos1 <= end1   and   obi->end1 >= pos1
		// meaning:   obi overlaps m along vertical/seq1

		for (bp=obi->firstSeg ; bp!=NULL ; bp=bp->nextSeg)
			{ if ((bp->type != horzSeg) && (bp->e1 >= pos1)) break; }

		// invariant: bp is either NULL or the first non-horizontal segment (in
		// this alignment) that intersects the line y=pos1

		if ((bp != NULL) && (bp->b1 <= pos1))
			{
			if (bp->type == diagSeg)
				x = signed_difference (bp->b2, pos2)	// x is how far to the
				  + signed_difference (pos1,   bp->b1);	// .. right of m the
			else // (bp->type == vertSeg)				// .. segment is, along
				x = signed_difference (bp->b2, pos2);	// .. the line y=pos1

			if ((x > 0) && ((unspos) x < rightOfBottom))
				{
				rightOfBottom  = (unspos) x;
				mRightOfBottom = obi;
				bRightOfBottom = bp;
				}
			else if ((x < 0) && ((unspos) -x < leftOfBottom))
				{
				leftOfBottom  = (unspos) -x;
				mLeftOfBottom = obi;
				bLeftOfBottom = bp;
				}
			}

		for ( ; bp!=NULL ; bp=bp->nextSeg)
			{ if (bp->type != horzSeg && bp->e1 >= end1) break; }

		if ((bp != NULL) && (bp->type != horzSeg) && (bp->e1 >= end1))
			{
			if (bp->type == diagSeg)
				x = signed_difference (bp->b2, end2)	// x is how far to the
				  + signed_difference (end1,   bp->b1);	// .. right of m the
			else // (bp->type == vertSeg)				// .. segment is, along
				x = signed_difference (bp->b2, end2);	// .. the line y=end1

			if ((x > 0) && ((unspos) x < rightOfTop))
				{
				rightOfTop  = (unspos) x;
				mRightOfTop = obi;
				bRightOfTop = bp;
				}
			else if ((x < 0) && ((unspos) -x < leftOfTop))
				{
				leftOfTop  = (unspos) -x;
				mLeftOfTop = obi;
				bLeftOfTop = bp;
				}
			}
		}

	m->rightAlign1 = mRightOfBottom;
	m->rightSeg1   = bRightOfBottom;
	m->rightAlign2 = mRightOfTop;
	m->rightSeg2   = bRightOfTop;
	m->leftAlign1  = mLeftOfBottom;
	m->leftSeg1    = bLeftOfBottom;
	m->leftAlign2  = mLeftOfTop;
	m->leftSeg2    = bLeftOfTop;
	}

//----------
//
// insert_align--
//	Insert a new alignment into the two lists of alignments, one ordered by
//	increasing beginning point (in vertical/seq1) and the other ordered by
//	decreasing end point.
//
//----------
//
// Arguments:
//	galign*		m:		The MSP that was used to anchor the alignment.
//	galign**	obi:	Pointer to the list of (previously computed) alignments,
//						.. ordered by increasing beginning point.  The list may
//						.. be empty (*obi == NULL).  This is updated by this
//						.. function.
//	galign**	oed:	Pointer to the list of (previously computed) alignments,
//						.. ordered by decreasing ending point.  The list may
//						.. be empty (*oed == NULL).  This is updated by this
//						.. function.
//
// Returns:
//	(nothing)
//
//----------

//=== stuff for snoopBlocks ===

#ifndef snoopBlocks
#define debugSnoopBlocks_6 ;
#endif // not snoopBlocks

#ifdef snoopBlocks

#define debugSnoopBlocks_6                                                   \
	fprintf (stderr, "adding alignment block [%8p]"                          \
	                 " b " unsposFmt " " unsposFmt                           \
	                 " e " unsposFmt " " unsposFmt                           \
	                 " s " scoreFmtSimple "\n",                              \
	                 m, m->pos1, m->pos2, m->end1, m->end2,                  \
					 (m->align == NULL)? ((score) 0) : m->align->s);

#endif // snoopBlocks


static void insert_align
   (galign*		m,
   	galign**	_obi,
   	galign**	_oed)
	{
	galign* 	mp;		// (mp scans list,
	galign*		mq;		//  .. mq is predecessor in scan direction)
	galign* 	obi = *_obi;
	galign* 	oed = *_oed;

	if (m->firstSeg == NULL)
		suicide ("insert_align: null first segment");

	debugSnoopBlocks_6;

	if (__builtin_expect(tls_sp_idx.active, 1))
		{
		SpatialAlignIdx* sp = &tls_sp_idx;
		m->insId = ++sp->ins_seq;

		u32 b1 = (u32)(m->pos1 >> SP_BIN_SHIFT);
		if (b1 >= sp->n_bins) b1 = sp->n_bins - 1u;
		mp = sp->obi_first[b1];
		if (mp != NULL)
			{
			while (mp != NULL && mp->pos1 < m->pos1) mp = mp->next;
			}
		else
			{
			int nb = sp_next_set_bit (sp->obi_bm, sp->bm_words, b1 + 1u);
			mp = (nb >= 0)? sp->obi_first[nb] : NULL;
			}
		mq = (mp != NULL)? mp->obiPrev : sp->obi_tail;
		m->obiPrev = mq;
		m->next    = mp;
		if (mq != NULL) mq->next    = m; else obi = m;
		if (mp != NULL) mp->obiPrev = m; else sp->obi_tail = m;
		if (sp->obi_first[b1] == NULL || m->pos1 <= sp->obi_first[b1]->pos1)
			{
			sp->obi_first[b1] = m;
			sp->obi_bm[b1 >> 6] |= (1ULL << (b1 & 63u));
			}

		u32 b2 = (u32)(m->end1 >> SP_BIN_SHIFT);
		if (b2 >= sp->n_bins) b2 = sp->n_bins - 1u;
		mp = sp->oed_first[b2];
		if (mp != NULL)
			{
			while (mp != NULL && mp->end1 > m->end1) mp = mp->prev;
			}
		else
			{
			int pb = (b2 > 0u)? sp_prev_set_bit (sp->oed_bm, b2 - 1u) : -1;
			mp = (pb >= 0)? sp->oed_first[pb] : NULL;
			}
		mq = (mp != NULL)? mp->oedPrev : sp->oed_tail;
		m->oedPrev = mq;
		m->prev    = mp;
		if (mq != NULL) mq->prev    = m; else oed = m;
		if (mp != NULL) mp->oedPrev = m; else sp->oed_tail = m;
		if (sp->oed_first[b2] == NULL || m->end1 >= sp->oed_first[b2]->end1)
			{
			sp->oed_first[b2] = m;
			sp->oed_bm[b2 >> 6] |= (1ULL << (b2 & 63u));
			}

		u32 span = b2 - b1 + 1u;
		if (__builtin_expect(sp->ov_used + span > sp->ov_cap, 0))
			{
			u32 nc = sp->ov_cap * 2u + span;
			sp->ov_nodes = (SpOvNode*)realloc_or_die ("sp_ov_nodes", sp->ov_nodes, (size_t)nc * sizeof(SpOvNode));
			sp->ov_cap = nc;
			}
		for (u32 b = b1; b <= b2; b++)
			{
			u32 idx = sp->ov_used++;
			sp->ov_nodes[idx].m    = m;
			sp->ov_nodes[idx].next = sp->ov_head[b];
			sp->ov_head[b] = idx;
			}

		*(_obi) = obi; *(_oed) = oed;
		return;
		}

	for (mq=NULL,mp=obi ; mp!=NULL ; mq=mp,mp=mp->next)
		{ if (mp->pos1 >= m->pos1) break; }

	if (mq != NULL) { mq->next = m;   m->next = mp; }
	           else { m->next = obi;  obi = m;      }

	for (mq=NULL,mp=oed ; mp!=NULL ; mq=mp,mp=mp->prev)
		{ if (mp->end1 <= m->end1) break; }

	if (mq != NULL) { mq->prev = m;   m->prev = mp; }
	           else { m->prev = oed;  oed = m;      }

	*(_obi) = obi; *(_oed) = oed;
	}

//----------
//
// update_LR_bounds--
//	As we move to a new DP row, update LY and RY, the actual column limits
//	for dynamic programming.
//
//----------
//
// Arguments:
//	int			reversed:	true  => the DP row advances downward
//							false => it advances upward
//	aliseg**	rightSeg:	Current constraining segments;  these may be
//	aliseg**	leftSeg:	.. updated by this function.
//	galign**	rightAlign:	Alignments containing those segments;  these may be
//	galign**	leftAlign:	.. updated by this function.
//	unspos		row:		The sweep row.
//	unspos		anchor1:	The position at which the alignment
//	unspos		anchor2:	.. began.
//	sgnpos*		L,			(pointer to) most recent bounding constraints;
//	sgnpos*		R:			.. these may be updated by this function.
//	unspos*		LY:			(pointer to) most recent Y-drop constraints;  these
//	unspos*		RY:			.. may lie strictly inside L and R;  these may be
//							.. updated by this function.
//
// Returns:
//  (nothing)
//
//----------

#if ((!defined snoopAlgorithm)&&(!defined snoopSubprobs))
#define snoopLR_forward_left_1  ;
#define snoopLR_forward_left_2  ;
#define snoopLR_forward_left_3  ;
#define snoopLR_forward_right_1 ;
#define snoopLR_forward_right_2 ;
#define snoopLR_forward_right_3 ;
#define snoopLR_reverse_left_1  ;
#define snoopLR_reverse_left_2  ;
#define snoopLR_reverse_left_3  ;
#define snoopLR_reverse_right_1 ;
#define snoopLR_reverse_right_2 ;
#define snoopLR_reverse_right_3 ;
#endif // not snoopAlgorithm and not snoopSubprobs


#if (defined snoopAlgorithm)

#define snoopLR_forward_left_1                                               \
	if (snoop)                                                               \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		if ((*leftSeg)->type == diagSeg)                                     \
			fprintf (stderr, "update_LR: L <- " sgnposFmt                    \
			                 " (on same diag seg)\n",                        \
			                 L);                                             \
		else                                                                 \
			fprintf (stderr, "update_LR: L <- " sgnposFmt                    \
			                 " (on same vert seg)\n",                        \
			                 L);                                             \
		}

#define snoopLR_forward_left_2                                               \
	if ((snoop) && (*leftSeg != NULL))                                       \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: L <- " sgnposFmt                        \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")\n",                                              \
		                 L,                                                  \
		                 (*leftSeg)->b1, (*leftSeg)->b2,                     \
		                 (*leftSeg)->e1, (*leftSeg)->e2);                    \
		}

#define snoopLR_forward_left_3                                               \
	if ((snoop) && (L > (sgnpos) LY))                                        \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: LY <- " unsposFmt                       \
		                 "\n",                                               \
		                 (unspos) max ((sgnpos) LY, L));                     \
		}


#define snoopLR_forward_right_1                                              \
	if (snoop)                                                               \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		if ((*rightSeg)->type == diagSeg)                                    \
			fprintf (stderr, "update_LR: L <- " sgnposFmt                    \
			                 " (on same diag seg)\n",                        \
			                 R);                                             \
		else                                                                 \
			fprintf (stderr, "update_LR: R <- " sgnposFmt                    \
			                 " (on same vert seg)\n",                        \
			                 R);                                             \
		}

#define snoopLR_forward_right_2                                              \
	if ((snoop) && (*rightSeg != NULL))                                      \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: R <- " sgnposFmt                        \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")\n",                                              \
		                 R,                                                  \
		                 (*rightSeg)->b1, (*rightSeg)->b2,                   \
		                 (*rightSeg)->e1, (*rightSeg)->e2);                  \
		}

#define snoopLR_forward_right_3                                              \
	if ((snoop) && (R < (sgnpos) RY))                                        \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: RY <- " unsposFmt                       \
		                 "\n",                                               \
		                 special_min (RY, R));                               \
		}

#define snoopLR_reverse_left_1                                               \
	if (snoop)                                                               \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		if ((*rightSeg)->type == diagSeg)                                    \
			fprintf (stderr, "update_LR: L <- " sgnposFmt                    \
			                 " (on same diag seg)\n",                        \
			                 L);                                             \
		else                                                                 \
			fprintf (stderr, "update_LR: L <- " sgnposFmt                    \
			                 " (on same vert seg)\n",                        \
			                 L);                                             \
		}

#define snoopLR_reverse_left_2                                               \
	if ((snoop) && (*rightSeg != NULL))                                      \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: L <- " sgnposFmt                        \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")\n",                                              \
		                 L,                                                  \
		                 (*rightSeg)->b1, (*rightSeg)->b2,                   \
		                 (*rightSeg)->e1, (*rightSeg)->e2);                  \
		}

#define snoopLR_reverse_left_3                                               \
	if ((snoop) && (L > (sgnpos) LY))                                        \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: LY <- " unsposFmt                       \
		                 "\n",                                               \
		                 (unspos) max ((sgnpos) LY, L));                     \
		}

#define snoopLR_reverse_right_1                                              \
	if (snoop)                                                               \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		if ((*leftSeg)->type == diagSeg)                                     \
			fprintf (stderr, "update_LR: R <- " sgnposFmt                    \
			                 " (on same diag seg)\n",                        \
			                 R);                                             \
		else                                                                 \
			fprintf (stderr, "update_LR: R <- " sgnposFmt                    \
			                 " (on same vert seg)\n",                        \
			                 R);                                             \
		}

#define snoopLR_reverse_right_2                                              \
	if ((snoop) && (*leftSeg != NULL))                                       \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: R <- " sgnposFmt                        \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")\n",                                              \
		                 R,                                                  \
		                 (*leftSeg)->b1, (*leftSeg)->b2,                     \
		                 (*leftSeg)->e1, (*leftSeg)->e2);                    \
		}

#define snoopLR_reverse_right_3                                              \
	if ((snoop) && (R < (sgnpos) RY))                                        \
		{                                                                    \
		if (!havePrinted)                                                    \
			{ fprintf (stderr, "\n");  havePrinted = true; }                 \
		fprintf (stderr, "update_LR: RY <- " unsposFmt                       \
		                 "\n",                                               \
		                 special_min (RY, R));                               \
		}

#endif // snoopAlgorithm


#if ((!defined snoopAlgorithm)&&(defined snoopSubprobs))

#define snoopLR_forward_left_1                                               \
	if (true)                                                                \
		{                                                                    \
		if ((*leftSeg)->type == diagSeg)                                     \
			fprintf (stderr, "\n    update_LR: L <- " sgnposFmt              \
			                 " (on same diag seg)",                          \
			                 L);                                             \
		else                                                                 \
			fprintf (stderr, "\n    update_LR: L <- " sgnposFmt              \
			                 " (on same vert seg)",                          \
			                 L);                                             \
		}

#define snoopLR_forward_left_2                                               \
	if (*leftSeg != NULL)                                                    \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: L <- " sgnposFmt                  \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")",                                                \
		                 L,                                                  \
		                 (*leftSeg)->b1, (*leftSeg)->b2,                     \
		                 (*leftSeg)->e1, (*leftSeg)->e2);                    \
		}

#define snoopLR_forward_left_3                                               \
	if (L > (sgnpos) LY)                                                     \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: LY <- " unsposFmt,                \
		                 (unspos) max ((sgnpos) LY, L));                     \
		}


#define snoopLR_forward_right_1                                              \
	if (true)                                                                \
		{                                                                    \
		if ((*rightSeg)->type == diagSeg)                                    \
			fprintf (stderr, "\n    update_LR: L <- " sgnposFmt              \
			                 " (on same diag seg)",                          \
			                 R);                                             \
		else                                                                 \
			fprintf (stderr, "\n    update_LR: R <- " sgnposFmt              \
			                 " (on same vert seg)",                          \
			                 R);                                             \
		}

#define snoopLR_forward_right_2                                              \
	if (*rightSeg != NULL)                                                   \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: R <- " sgnposFmt                  \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")",                                                \
		                 R,                                                  \
		                 (*rightSeg)->b1, (*rightSeg)->b2,                   \
		                 (*rightSeg)->e1, (*rightSeg)->e2);                  \
		}

#define snoopLR_forward_right_3                                              \
	if (R < (sgnpos) RY)                                                     \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: RY <- " unsposFmt,                \
		                 special_min (RY, R));                               \
		}

#define snoopLR_reverse_left_1                                               \
	if (true)                                                                \
		{                                                                    \
		if ((*rightSeg)->type == diagSeg)                                    \
			fprintf (stderr, "\n    update_LR: L <- " sgnposFmt              \
			                 " (on same diag seg)",                          \
			                 L);                                             \
		else                                                                 \
			fprintf (stderr, "\n    update_LR: L <- " sgnposFmt              \
			                 " (on same vert seg)",                          \
			                 L);                                             \
		}

#define snoopLR_reverse_left_2                                               \
	if (*rightSeg != NULL)                                                   \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: L <- " sgnposFmt                  \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")",                                                \
		                 L,                                                  \
		                 (*rightSeg)->b1, (*rightSeg)->b2,                   \
		                 (*rightSeg)->e1, (*rightSeg)->e2);                  \
		}

#define snoopLR_reverse_left_3                                               \
	if (L > (sgnpos) LY)                                                     \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: LY <- " unsposFmt,                \
		                 (unspos) max ((sgnpos) LY, L));                     \
		}

#define snoopLR_reverse_right_1                                              \
	if (true)                                                                \
		{                                                                    \
		if ((*leftSeg)->type == diagSeg)                                     \
			fprintf (stderr, "\n    update_LR: R <- " sgnposFmt              \
			                 " (on same diag seg)",                          \
			                 R);                                             \
		else                                                                 \
			fprintf (stderr, "\n    update_LR: R <- " sgnposFmt              \
			                 " (on same vert seg)",                          \
			                 R);                                             \
		}

#define snoopLR_reverse_right_2                                              \
	if (*leftSeg != NULL)                                                    \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: R <- " sgnposFmt                  \
		                 " (on new seg " unsposSlashFmt " " unsposSlashFmt   \
		                 ")",                                                \
		                 R,                                                  \
		                 (*leftSeg)->b1, (*leftSeg)->b2,                     \
		                 (*leftSeg)->e1, (*leftSeg)->e2);                    \
		}

#define snoopLR_reverse_right_3                                              \
	if (R < (sgnpos) RY)                                                     \
		{                                                                    \
		fprintf (stderr, "\n    update_LR: RY <- " unsposFmt,                \
		                 special_min (RY, R));                               \
		}

#endif // not snoopAlgorithm and snoopSubprobs


static unspos special_min(unspos RY, sgnpos R);
static unspos special_min(unspos RY, sgnpos R)
	{
	// ideally we would return min(RY,R);  but R is signed, so if R is negative
	// we need to return zero (since we are to return an unsigned);  if R is
	// positive then we can return min(RY,R), but we may as well compute it
	// ourselves (instead of calling min);  note that the cast of R to unsigned
	// only occurs when R is positive, so we needn't worry about it causing
	// overflaw (and yes, I mean overflaw not overflow)

	if      (R <= 0)          return 0;
	else if ((unspos) R < RY) return R;
	else                      return RY;
	}

static void update_LR_bounds
   (int			reversed,
	aliseg**	rightSeg,
	aliseg**	leftSeg,
	galign**	rightAlign,
	galign**	leftAlign,
	unspos		row,
	unspos		anchor1,
	unspos		anchor2,
	sgnpos*		_L,
	sgnpos*		_R,
	unspos*		_LY,
	unspos*		_RY)
	{
	sgnpos		L  = *_L;
	sgnpos		R  = *_R;
	unspos		LY = *_LY;
	unspos		RY = *_RY;
#ifdef snoopAlgorithm
	int			snoop = true;
	int			havePrinted = false;
#endif // snoopAlgorithm

	dbg_timing_gapped_extend_sub (debugClockUpdateLrBounds);

#ifdef snoopAlgorithm
#if ((defined debugPosA1) && (defined debugPosB1))
	snoop = ((anchor1 == debugPosA1) && (anchor2 == debugPosA2))
	     || ((anchor1 == debugPosB1) && (anchor2 == debugPosB2));
#elif (defined debugPosA1)
	snoop = (anchor1 == debugPosA1) && (anchor2 == debugPosA2);
#elif (defined debugPosB1)
	snoop = (anchor1 == debugPosB1) && (anchor2 == debugPosB2);
#endif // debugPosA1,debugPosB1
#endif // snoopAlgorithm

	// handle forward search (DP row advances upward)

	if (!reversed)
		{
		if (*leftSeg != NULL)
			{
			if ((*leftSeg)->e1 >= row + anchor1)	// stay on same segment
				{
				if ((*leftSeg)->type == diagSeg) L++;
				snoopLR_forward_left_1;
				}
			else									// move to next segment
				{
				L = next_sweep_seg (/*right*/ false, leftSeg, leftAlign,
				                    row, anchor1, anchor2) + 1;
				snoopLR_forward_left_2;
				}
			}

		if (*leftSeg != NULL) // (next_sweep_seg may have changed *leftSeg)
			{
			snoopLR_forward_left_3;
			LY = (unspos) max ((sgnpos) LY, L);
			}

		if (*rightSeg != NULL)
			{
			if ((*rightSeg)->e1 >= row + anchor1)	// stay on same segment
				{
				if ((*rightSeg)->type == diagSeg) R++;
				snoopLR_forward_right_1;
				}
			else									// move to next segment
				{
				R = next_sweep_seg (/*right*/ true, rightSeg, rightAlign,
				                    row, anchor1, anchor2) - 1;
				snoopLR_forward_right_2;
				}
			}

		if (*rightSeg != NULL) // (next_sweep_seg may have changed *rightSeg)
			{
			snoopLR_forward_right_3;
			RY = special_min (RY, R);
			}
		}

	// handle reversed search (DP row advances downward)

	else
		{
		if (*rightSeg != NULL)
			{
			if ((*rightSeg)->b1 <= anchor1 - row)	// stay on same segment
				{
				if ((*rightSeg)->type == diagSeg) L++;
				snoopLR_reverse_left_1;
				}
			else									// move to next segment
				{
				L = prev_sweep_seg (/*right*/ true, rightSeg, rightAlign,
				                    row, anchor1, anchor2) + 1;
				snoopLR_reverse_left_2;
				}
			}

		if (*rightSeg != NULL) // (prev_sweep_seg may have changed *rightSeg)
			{
			snoopLR_reverse_left_3;
			LY = (unspos) max ((sgnpos) LY, L);
			}

		if (*leftSeg != NULL)
			{
			if ((*leftSeg)->b1 <= anchor1 - row)	// stay on same segment
				{
				if ((*leftSeg)->type == diagSeg) R++;
				snoopLR_reverse_right_1;
				}
			else									// move to next segment
				{
				R = prev_sweep_seg (/*right*/ false, leftSeg, leftAlign,
				                    row, anchor1, anchor2) - 1;
				snoopLR_reverse_right_2;
				}
			}

		if (*leftSeg != NULL) // (prev_sweep_seg may have changed *leftSeg)
			{
			snoopLR_reverse_right_3;
			RY = special_min (RY, R);
			}
		}

	*_L  = L;
	*_R  = R;
	*_LY = LY;
	*_RY = RY;

	dbg_timing_gapped_extend_add (debugClockUpdateLrBounds);
	}

//----------
//
// next_sweep_seg--
//	Move to the next leftSeg or rightSeg in a forward (upward) sweep.
// prev_sweep_seg--
//	Move to the previous leftSeg or rightSeg in a reverse (downward) sweep.
//
//----------
//
// Arguments:
//	int			lookRight:	true  => move to the next alignment to the right
//							         .. when we run off the end of an alignment
//							false => move to next alignment to left instead
//	aliseg**	bp:			Current constraining segment;  may be updated by
//							.. this function.
//	galign**	mp:			Alignment containing that segment;  may be updated
//							.. by this function.
//	unspos		row:		The sweep row.
//	unspos		anchor1:	The position at which the alignment
//	unspos		anchor2:	.. began.
//
// Returns:
//  The column position of the next (or previous) leftSeg or rightSeg if there
//	is one;  otherwise, the column position of the next (or previous) leftAlign
//	or rightAlign.  If there is also no such alignment, zero is returned.
//
//----------

static sgnpos next_sweep_seg
   (int			lookRight,
	aliseg**	bp,
	galign**	mp,
	unspos		row,
	unspos		anchor1,
	unspos		anchor2)
	{
	sgnpos		col;

	dbg_timing_gapped_extend_sub (debugClockNextSweepSeg);

	// move to the next segment, if there is one

	*bp = (*bp)->nextSeg;
	if (*bp != NULL)
		{
		if (((*bp)->type == horzSeg) && ((*bp = (*bp)->nextSeg) == NULL))
			suicide ("Last alignment segment was horizontal");

		col = signed_difference ((*bp)->b2, anchor2);
		dbg_timing_gapped_extend_add (debugClockNextSweepSeg);
		return col;
		}

	// we've run off the end (top) of an alignment;  move to the next one

	if (lookRight) { *bp = (*mp)->rightSeg2;  *mp = (*mp)->rightAlign2; }
	          else { *bp = (*mp)->leftSeg2;   *mp = (*mp)->leftAlign2;  }

	if (*bp == NULL)
		{
		dbg_timing_gapped_extend_add (debugClockNextSweepSeg);
		return 0;	// no constraint; there was no "next alignment"
		}

	// figure out the column where the start of the new segment intersects the
	// line y=row

	if ((*bp)->type == diagSeg)
		col = (sgnpos) row
		    + signed_difference ((*bp)->b2, anchor2)
		    - signed_difference ((*bp)->b1, anchor1);
	else  // we jumped to a vertical segment
		col = signed_difference ((*bp)->b2, anchor2);

	dbg_timing_gapped_extend_add (debugClockNextSweepSeg);
	return col;
	}


static sgnpos prev_sweep_seg
   (int			lookRight,
	aliseg**	bp,
	galign**	mp,
	unspos		row,
	unspos		anchor1,
	unspos		anchor2)
	{
	sgnpos		col;

	dbg_timing_gapped_extend_sub (debugClockPrevSweepSeg);

	// move to the previous segment, if there is one

	*bp = (*bp)->prevSeg;
	if (*bp != NULL)
		{
		if (((*bp)->type == horzSeg) && ((*bp = (*bp)->prevSeg) == NULL))
			suicide ("First alignment segment was horizontal");
		col = signed_difference (anchor2, (*bp)->e2);
		dbg_timing_gapped_extend_add (debugClockPrevSweepSeg);
		return col;
		}

	// we've run off the front (bottom) of an alignment;  move to the previous
	// one

	if (lookRight) { *bp = (*mp)->rightSeg1;  *mp = (*mp)->rightAlign1; }
	          else { *bp = (*mp)->leftSeg1;   *mp = (*mp)->leftAlign1;  }

	if (*bp == NULL)
		{
		dbg_timing_gapped_extend_add (debugClockPrevSweepSeg);
		return 0;	// no constraint; there was no "previous alignment"
		}

	// figure out the column where the end of the new segment intersects the
	// line y=row

	if ((*bp)->type == diagSeg)
		col = (sgnpos) row
		    + signed_difference (anchor2, (*bp)->e2)
		    - signed_difference (anchor1, (*bp)->e1);
	else  // we jumped to a vertical segment
		col = signed_difference (anchor2, (*bp)->e2);

	dbg_timing_gapped_extend_add (debugClockPrevSweepSeg);
	return col;
	}

//----------
//
// update_active_segs--
//	As we move to a new sweep row, update the list of segments that intersect
//	the sweep row within the feasible region.
//
//----------
//
// Arguments:
//	int			reversed:	true  => the DP row advances downward
//							false => it advances upward
//	activeseg**	active:		The list of active segments.  This may be updated
//							.. by this function.
//	galign**	alignList:	Alignments in advance of the sweep row.  This may
//							.. be updated by this function.
//	dpCell*		dp:			First DP cell in (conceptual) sweep row.  This is
//							.. indexed from LY to RY, inclusive.
//	unspos		row:		The sweep row.
//	unspos		anchor1:	The position at which the alignment
//	unspos		anchor2:	.. began.
//	unspos		LY, RY:		Current Y-drop constraints.
//
// Returns:
//  (nothing)
//
//----------

static aliseg* next_seg (aliseg* bp, int reversed)
	{ return (reversed)? bp->prevSeg : bp->nextSeg; }

static void update_active_segs
   (int			reversed,
	activeseg**	_active,
	galign**	_alignList,
	u32*		dpMask,
	u32			maskTag,
	unspos		row,
	unspos		anchor1,
	unspos		anchor2,
	unspos		LY,
	unspos		RY)
	{
	activeseg*	active    = *_active;
	galign*		alignList = *_alignList;
	activeseg*	act;

	dbg_timing_gapped_extend_sub (debugClockUpdateActiveSegs);

	// process currently active segments (those that intersect the sweep row)

	for (act=active ; act!=NULL ; act=act->next)
		{
		if (act->type == horzSeg)
			suicide ("Impossible horizontal segment.");

		if (act->lastRow >= row)
			{ // sweep row still intersects this segment
			if (act->type == diagSeg)
				act->x++;
			if ((act->x >= LY) && (act->x <= RY))
				dpMask[act->x] = maskTag;
			}
		else if ((act->seg = next_seg(act->seg, reversed)) != NULL)
		   	{ // sweep row intersects the next segment of this alignment;
		   	// move to the next segment and mask its intial DP cells
			build_active_seg (reversed, act, dpMask, maskTag, row, anchor1, anchor2, LY, RY);
			if (act->type == horzSeg)
				{
				act->seg = next_seg (act->seg, reversed);
				build_active_seg (reversed, act, dpMask, maskTag,
				                  row, anchor1, anchor2, LY, RY);
				}
			}
		else
			{ // sweep row has passed the end of this alignment
			act->filter = 1;  // (mark it for deletion)
			}
		}

	// add any other alignments the sweep row now intersects, adding the
	// first segment (from the appropriate end) to the active list and
	// masking its intial DP cells

	if (!reversed)
		{
		while ((alignList!=NULL) && (alignList->pos1 - anchor1 == row))
			{
			active = add_new_active (reversed, active, alignList,
			                         dpMask, maskTag, row, anchor1, anchor2, LY, RY);
			alignList = alignList->next;
			}
		}
	else
		{
		while ((alignList != NULL) && (anchor1 - alignList->end1 == row))
			{
			active = add_new_active (reversed, active, alignList,
			                         dpMask, maskTag, row, anchor1, anchor2, LY, RY);
			alignList = alignList->prev;
			}
		}

	filter_active_segs (&active, 0); // delete blocks whose filter is not 0

	*_active    = active;
	*_alignList = alignList;

	dbg_timing_gapped_extend_add (debugClockUpdateActiveSegs);
	}

//----------
//
// build_active_seg--
//	Create an active segment record for a given segment, and mask any DP
//	cells that it intersects.
//
//----------
//
// Arguments:
//	int			reversed:	true  => the DP row advances downward
//							false => it advances upward
//	activeseg*	act:		The active segment record, which already contains
//							.. the proper segment, but nothing else.
//	dpCell*		dp:			First DP cell in (conceptual) sweep row.  This is
//							.. indexed from LY to RY, inclusive.
//	unspos		row:		The sweep row.
//	unspos		anchor1:	The position at which the alignment
//	unspos		anchor2:	.. began.
//	unspos		LY, RY:		Current Y-drop constraints.
//
// Returns:
//  (nothing)
//
//----------

static void build_active_seg
   (int			reversed,
	activeseg*	act,
	u32*		dpMask,
	u32			maskTag,
	unspos		row,
	unspos		anchor1,
	unspos		anchor2,
	unspos		LY,
	unspos		RY)
	{
	unspos		horzEnd, iMin, iMax, i;

	act->type = act->seg->type;

	// nota bene:  the following assigns to act->x and act->lastRow always
	//             result in non-neagtive values

	if (!reversed)
		{
		act->x       = act->seg->b2 - anchor2;
		act->lastRow = act->seg->e1 - anchor1;
		}
	else
		{
		act->x       = anchor2 - act->seg->e2;
		act->lastRow = anchor1 - act->seg->b1;
		}

	if (act->type != horzSeg)
		{
		if ((act->x >= LY) && (act->x <= RY))
			dpMask[act->x] = maskTag;
		}
	else
		{
		horzEnd = (!reversed)? act->seg->e2 - anchor2
		                     : anchor2 - act->seg->b2;
		iMin = max (LY, act->x);
		iMax = min (RY, horzEnd);
		for (i=iMin ; i<=iMax ; i++)
			dpMask[i] = maskTag;
		}
	}

//----------
//
// add_new_active--
//	Create a new active segment record and add it to the list, containing
//	the given alignment's terminal segment.
//
//----------
//
// Arguments:
//	int			reversed:	true  => the DP row advances downward
//							false => it advances upward
//	activeseg*	active:		The list of active segments.  Upon return, the
//							.. caller should assign this function's return
//							.. value to this.
//	galign*		alignList:	Alignments in advance of the sweep row.  This may
//							.. be updated by this function.
//	dpCell*		dp:			First DP cell in (conceptual) sweep row.  This is
//							.. indexed from LY to RY, inclusive.
//	unspos		row:		The sweep row.
//	unspos		anchor1:	The position at which the alignment
//	unspos		anchor2:	.. began.
//	unspos		LY, RY:		Current Y-drop constraints.
//
// Returns:
//	Pointer to the head of the active segment list, which may be the newly
//	created node.
//
//----------

static activeseg* add_new_active
   (int			reversed,
   	activeseg*	active,
   	galign*		alignList,
	u32*		dpMask,
	u32			maskTag,
	unspos		row,
	unspos		anchor1,
	unspos		anchor2,
	unspos		LY,
	unspos		RY)
	{
	activeseg* act = malloc_or_die ("add_new_active", sizeof(activeseg));

	act->filter = 0;
	if (!reversed) act->seg = alignList->firstSeg;
	          else act->seg = alignList->lastSeg;
	act->next = active;
	build_active_seg (reversed, act, dpMask, maskTag, row, anchor1, anchor2, LY, RY);

	return act;
	}

//----------
//
// filter_active_segs--
//	Remove (dispose of) active segments with filter values NOT equal to some
//	specified value.
//
//----------
//
// Arguments:
//	activeseg**	active:	List of segments.
//	int			filter:	The filter value of segments to KEEP.  The active
//						.. records for all other segments are removed from the
//						.. list and disposed of.
//
// Returns:
//  (nothing)
//
//----------

static void filter_active_segs
   (activeseg**	active,
	int			filter)
	{
	activeseg* prevAct, *act;

	dbg_timing_gapped_extend_sub (debugClockFilterActiveSegs);

	for (prevAct=NULL,act=(*active); act!=NULL ; )
		{
		if (act->filter == filter)
			{
			prevAct = act;
			act = act->next;
			}
		else if (prevAct != NULL)
			{
			prevAct->next = act->next;
			free_if_valid ("filter_active_segs", act);
			act = prevAct->next;
			}
		else
			{
			*active = act->next;
			free_if_valid ("filter_active_segs", act);
			act = *active;
			}
		}

	dbg_timing_gapped_extend_add (debugClockFilterActiveSegs);
	}

//----------
//
// format_alignment--
//	Process the edit script for a newly computed alignment by (1) storing a
//	linked-list form with the seeding MSP and (2) augmenting the edit script
//	into a form suitable for returning to the calling program.
//
//----------
//
// Arguments:
//	alignio* io:	The alignment to format.
//	galign* m:		The MSP that was used to anchor the alignment.
//
// Returns:
//	Pointer to the newly allocated alignment description.
//
//----------

static alignel* format_alignment
   (alignio*	io,
	galign*		m)
	{
	unspos		beg1, end1, beg2, end2;
	unspos		height, width, i, j, startI, startJ, run;
	u32			opIx;
	editscript*	script;
	u8*			seq1, *seq2;
	alignel*	a;

	beg1   = io->start1 + 1;
	end1   = io->stop1  + 1;
	beg2   = io->start2 + 1;
	end2   = io->stop2  + 1;
	script = io->script;
	seq1   = io->seq1;
	seq2   = io->seq2;

	height = end1 - beg1 + 1;
	width  = end2 - beg2 + 1;

	if (tls_seg_arena.active)
		{
		m->segArr = seg_arena_reserve (&tls_seg_arena, 2u * script->len + 2u);
		m->nSegs  = 0u;
		}
	else
		{
		m->segArr = NULL;
		m->nSegs  = 0u;
		}

	opIx = 0;
	for (i=j=0 ; (i<height)||(j<width) ; )
		{
		startI = i;  startJ = j;
		run = edit_script_run_of_subs (script, &opIx);
		i += run; j += run;

		save_seg (m, beg1+startI-1, beg2+startJ-1, beg1+i-2, beg2+j-2);
		if (i < height || j < width)
			edit_script_indel_len (script, &opIx, &i, &j);
    	}

	a = malloc_or_die ("format_alignment", sizeof(alignel));
	a->script    = script;
	a->beg1      = beg1;  a->beg2 = beg2;
	a->end1      = end1;  a->end2 = end2;
	a->seq1      = seq1;  a->seq2 = seq2;
	a->s         = io->s;
	a->next      = NULL;
	a->isTrivial = false;
	a->hspId     = m->hspId;

	return a;
	}

//----------
//
// save_seg--
//	Add a gap-free segment to a seeding MSP, inserting a vertical or horizontal
//	piece before it if appropriate.
//
//----------
//
// Arguments:
//	galign*	m:		The MSP to add the segment to.
//	unspos	b1, b2:	The segment's starting position.
//	unspos	e1, e2:	The segment's ending position.
//
// Returns:
//	(nothing)
//
//----------

static void insert_seg_to_tail (galign* mp, aliseg* bp);

static void save_seg
   (galign*	m,
	unspos	b1,
	unspos	b2,
	unspos	e1,
	unspos	e2)
	{
	aliseg* bp;
	aliseg* bq;

	if (__builtin_expect(tls_seg_arena.active, 1))
		{
		if (m->firstSeg == NULL)
			{
			bp = seg_arena_push (&tls_seg_arena);
			if (m->segArr == NULL) m->segArr = bp;
			m->nSegs = 1u;
			bp->b1 = b1;  bp->b2 = b2;  bp->e1 = e1;  bp->e2 = e2;
			bp->type = diagSeg;
			m->firstSeg = bp->prevSeg = bp->nextSeg = bp;
			return;
			}
		bq = seg_arena_push (&tls_seg_arena);
		bq->type = ((b1 == m->firstSeg->prevSeg->e1+1)? horzSeg : vertSeg);
		bq->b1 = m->firstSeg->prevSeg->e1 + 1;
		bq->b2 = m->firstSeg->prevSeg->e2 + 1;
		bq->e1 = b1 - 1;
		bq->e2 = b2 - 1;
		insert_seg_to_tail (m, bq);

		bp = seg_arena_push (&tls_seg_arena);
		bp->b1 = b1;  bp->b2 = b2;  bp->e1 = e1;  bp->e2 = e2;
		bp->type = diagSeg;
		insert_seg_to_tail (m, bp);
		m->nSegs += 2u;
		return;
		}

	bp = malloc_or_die ("save_seg bp", sizeof(aliseg));

	bp->b1 = b1;
	bp->b2 = b2;
	bp->e1 = e1;
	bp->e2 = e2;
	bp->type = diagSeg;

	// if the alignment is empty, create it with this as the first segment

	if (m->firstSeg == NULL)
		{
		m->firstSeg = bp->prevSeg = bp->nextSeg = bp;
		return;
		}

	// otherwise, we insert it at the tail, with a preceding vertical or
	// horizontal segment;  we assume the previous tail was a diagonal segment
	// (since they are the only type ever added to the tail);  further, we
	// assume that the previous tail ends on either the y=b1-1 or x=b2-1 line
	// (but not both)

	bq = malloc_or_die ("save_seg bq", sizeof(aliseg));
	bq->type = ((b1 == m->firstSeg->prevSeg->e1+1)? horzSeg : vertSeg);
	bq->b1 = m->firstSeg->prevSeg->e1 + 1;
	bq->b2 = m->firstSeg->prevSeg->e2 + 1;
	bq->e1 = b1 - 1;
	bq->e2 = b2 - 1;

	insert_seg_to_tail (m, bq);
	insert_seg_to_tail (m, bp);
	}

static void insert_seg_to_tail (galign* mp, aliseg* bp)
	{
	bp->prevSeg                    = mp->firstSeg->prevSeg;
	bp->nextSeg                    = mp->firstSeg;
	mp->firstSeg->prevSeg->nextSeg = bp;
	mp->firstSeg->prevSeg          = bp;
	}

//----------
// [[-- a seed hit reporter function --]]
//
// gappily_extend_hsps--
//	Perform a gapped extension of a seed hit or HSP.
//
// Arguments and Return value: (see seed_search.h)
//
//----------

u32 gappily_extend_hsps
   (void*	_info,
	unspos	pos1,
	unspos	pos2,
	unspos	length,
	score	s)
	{
	hitrepgappily*	info = (hitrepgappily*) _info;
	seq*			seq1 = info->seq1;
	seq*			seq2 = info->seq2;
	seqpartition*	sp1  = &seq1->partition;
	seqpartition*	sp2  = &seq2->partition;
	partition*		p1, *p2;
	unspos			peak;
	alignio			io;
	galign			mp;
	aliseg*			bp, *bq;
	u32				hIx, h;
	u32				returnVal;

	//fprintf (stderr, "working on segment " unsposSlashFmt " " unsposFmt "\n",
	//                 pos1-length, pos2-length, length);

	if (gapped_extend_dbgShowHsps)
		{
		fprintf (stderr, "\n");
		dump_aligned_nucleotides
			 (stderr, seq1, pos1-length, seq2, pos2-length, length);
		}

	// (move pos1/pos2 from end of segment to start)

	pos1 -= length;
	pos2 -= length;

	// $$$ move this test to set_up_hit_processor()

	if (info->scoreThresh.t != 'S')
		suicidef ("gappily_extend_hsps can't handle score threshold %s",
		          score_thresh_to_string (&info->scoreThresh));

	// reduce the HSP to a single point

	peak = segment_peak (seq1->v+pos1, seq2->v+pos2, length, info->scoring);
	pos1 += peak;
	pos2 += peak;
	//length = 0; // (unnecessary)

#ifdef debugHspImmediate
	fprintf (stderr, "hsp: " unsposSlashFmt " -> " unsposSlashFmt "\n",
	                 pos1-peak, pos2-peak, pos1, pos2);
#endif

	if (gapped_extend_dbgShowAnchors)
		{
		segtable st;
		segment* seg = &st.seg[0];

		st.size          = 1;
		st.len           = 1;
		st.haveScores    = true;
		st.coverageLimit = 0;
		st.coverage      = length;
		st.lowScore      = s;
		seg->pos1        = pos1;
		seg->pos2        = pos2;
		seg->length      = 0;
		seg->s           = s;
		seg->id          = seq2->revCompFlags;
		seg->scoreCov    = length;
		seg->filter      = false;

		write_segments (stderr, &st, seq1, seq2, false, gapped_extend_dbgShowAnchorsHowOften);
		}

	// build the alignio record for ydrop_align()

	io.seq1 = seq1->v;
	io.seq2 = seq2->v;
	io.rev1 = info->rev1;
	io.rev2 = info->rev2;
	io.low1 = 0;   io.len1 = io.high1 = seq1->len;
	io.low2 = 0;   io.len2 = io.high2 = seq2->len;

	io.scoring    = info->scoring;
	io.yDrop      = info->yDrop;
	io.trimToPeak = info->trimToPeak;

	io.anchor1 = pos1;
	io.anchor2 = pos2;

	if (sp1->p != NULL)
		{
		p1 = lookup_partition (seq1, io.anchor1);
		io.low1  = p1->sepBefore + 1;
		io.high1 = p1->sepAfter;
		}

	if (sp2->p != NULL)
		{
		p2 = lookup_partition (seq2, io.anchor2);
		io.low2  = p2->sepBefore + 1;
		io.high2 = p2->sepAfter;
		}

	if (info->traceback == NULL)
		suicide ("gappily_extend_hsps was given a NULL traceback pointer.");
	io.tb = info->traceback;

	// perform alignment

	io.leftAlign  = NULL;		// (convince ydrop_align() that there are no
	io.rightAlign = NULL;		//  .. neighboring/bounding alignments
	io.leftSeg    = NULL;		//  .. to worry about)
	io.rightSeg   = NULL;
	io.aboveList  = NULL;
	io.belowList  = NULL;

	ydrop_align (&io);			// (find the gapped alignment)

#ifdef debugHspImmediate
	fprintf (stderr, "  gappily: " unsposSlashFmt " " unsposSlashFmt " " scoreFmt "\n",
	                 io.start1, io.start2, io.stop1, io.stop2, io.s);
#endif

    if (io.s < info->scoreThresh.s)
		{
#ifdef debugHspImmediate
		fprintf (stderr, "  gappily: (fails score thresh, " scoreFmt "<" scoreFmt ")\n",
		                 io.s, info->scoreThresh.s);
#endif
		free_if_valid ("gappily_extend_hsps io.script", io.script);
		mp.firstSeg = NULL;
		mp.align    = NULL;
		goto return_zero;		// (the alignment score is too low)
		}

	mp.firstSeg = NULL;			// (convert the alignment to a linked list)
	mp.align    = format_alignment (&io, &mp);
	mp.pos1     = io.start1;
	mp.pos2     = io.start2;
	mp.end1     = io.stop1;
	mp.end2     = io.stop2;

	if (mp.firstSeg == NULL)
		goto return_zero;		// (the alignment is empty)

	mp.lastSeg = mp.firstSeg->prevSeg;	// (record the alignment's tail and
	mp.firstSeg->prevSeg				//  .. detach the circular pointer)
	  = mp.lastSeg->nextSeg = NULL;

	// subject the alignment to the user's guantlet of filtering settings

	if ((info->minIdentity > 0) || (info->maxIdentity < 1))
		{
		mp.align = filter_aligns_by_identity
		             (seq1, seq2, mp.align, info->minIdentity, info->maxIdentity);
		if (mp.align == NULL) goto return_zero;
		}

	if ((info->minCoverage > 0) || (info->maxCoverage < 1))
		{
		mp.align = filter_aligns_by_coverage
		             (seq1, seq2, mp.align, info->minCoverage, info->maxCoverage);
		if (mp.align == NULL) goto return_zero;
		}

	if ((info->minContinuity > 0) || (info->maxContinuity < 1))
		{
		mp.align = filter_aligns_by_continuity
		             (mp.align, info->minContinuity, info->maxContinuity);
		if (mp.align == NULL) goto return_zero;
		}

	if (info->minMatchCount > 0)
		{
		mp.align = filter_aligns_by_match_count
		             (seq1, seq2, mp.align, info->minMatchCount);
		if (mp.align == NULL) goto return_zero;
		}

	if (info->maxMismatchCount >= 0)
		{
		mp.align = filter_aligns_by_mismatch_count
					  (seq1, seq2, mp.align, info->maxMismatchCount);
		if (mp.align == NULL) goto return_zero;
		}

	if (info->maxSeparateGapsCount >= 0)
		{
		mp.align = filter_aligns_by_num_gaps
					  (mp.align, info->maxSeparateGapsCount);
		if (mp.align == NULL) goto return_zero;
		}

	if (info->maxGapColumnsCount >= 0)
		{
		mp.align = filter_aligns_by_num_gap_columns
					  (mp.align, info->maxGapColumnsCount);
		if (mp.align == NULL) goto return_zero;
		}

	// if we're to prevent duplicates, compute the alignment's hash and make
	// sure we haven't already seen it

	if (info->alignmentHashes != NULL)
		{
		// if the list is already *past* full, we don't need to check whether
		// this alignment is a duplicate, we can just reject it

		if (info->alignmentHashesSeen > info->alignmentHashesSize)
			goto return_zero;

		// compute the hash value and check if we've seen it before;  note that
		// if the list is *just* full, we still need to check, and only reject
		// if it is truly a duplicate;  this allows the calling routine to
		// properly detect when the number of alignments exceeds the limit

		h = alignment_hash (mp.align->beg1, mp.align->end1, seq1->revCompFlags,
		                    mp.align->beg2, mp.align->end2, seq2->revCompFlags,
		                    /*script*/ NULL);

		for (hIx=0 ; hIx<info->alignmentHashesSeen ; hIx++)
			{
			if (hIx >= info->alignmentHashesSize) break;
			if (info->alignmentHashes[hIx] == h)
				goto return_zero;
			}

		hIx = info->alignmentHashesSeen++;
		if (hIx >= info->alignmentHashesSize)
			goto return_one;

		info->alignmentHashes[hIx] = h;
		}

	// the alignment has satisfied all the user's criteria-- print it

	if (info->deGapifyOutput) print_align_list_segments (mp.align);
	                     else print_align_list          (mp.align);

return_one:
	free_align_list (mp.align);
	mp.align = NULL;

	returnVal = 1;
	goto cleanup;

return_zero:
	if (mp.align != NULL)
		{
		free_align_list (mp.align);
		mp.align = NULL;
		}
	returnVal = 0;
	goto cleanup;

cleanup:
	if ((mp.align != NULL) && (mp.align->script != NULL))
		free_if_valid ("gappily_extend_hsps mp.script", mp.align->script);

	for (bp=mp.firstSeg ; bp!=NULL ; bp=bq)
		{ bq = bp->nextSeg;  free_if_valid ("gappily_extend_hsps seg", bp); }

	return returnVal;
	}

//----------
//
// dump_alignio_input, dump_alignio_output--
//	Dump the contents of ydrop_align's io record.
//
//----------

#ifdef snoopAlignioInput

static void dump_alignio_input
   (FILE*		f,
	alignio*	io)
	{
	fprintf (f, "=====\n");

	fprintf (f, "seq1       = %8p\n",           io->seq1);
	fprintf (f, "rev1       = %8p\n",           io->rev1);
	fprintf (f, "len1       = " unsposFmt "\n", io->len1);
	fprintf (f, "low1       = " unsposFmt "\n", io->low1);
	fprintf (f, "high1      = " unsposFmt "\n", io->high1);
	fprintf (f, "anchor1    = " unsposFmt "\n", io->anchor1);

	fprintf (f, "seq2       = %8p\n",           io->seq2);
	fprintf (f, "rev2       = %8p\n",           io->rev2);
	fprintf (f, "len2       = " unsposFmt "\n", io->len2);
	fprintf (f, "low2       = " unsposFmt "\n", io->low2);
	fprintf (f, "high2      = " unsposFmt "\n", io->high2);
	fprintf (f, "anchor2    = " unsposFmt "\n", io->anchor2);

	fprintf (f, "scoring    = %8p\n",           io->scoring);
	fprintf (f, "yDrop      = " scoreFmt "\n",  io->yDrop);
	fprintf (f, "trim       = %s\n",            (io->trimToPeak)? "yes" : "no");
	fprintf (f, "tb         = %8p\n",           io->tb);

	fprintf (f, "leftAlign  = %8p\n",           io->leftAlign);
	fprintf (f, "rightAlign = %8p\n",           io->rightAlign);
	fprintf (f, "leftSeg    = %8p\n",           io->leftSeg);
	fprintf (f, "rightSeg   = %8p\n",           io->rightSeg);
	fprintf (f, "aboveList  = %8p\n",           io->aboveList);
	fprintf (f, "belowList  = %8p\n",           io->belowList);
	}

#endif // snoopAlignioInput


#if ((defined(snoopAlignioOutput)) || (defined(snoopEditScripts)))

static void dump_alignio_output
   (FILE*		f,
	alignio*	io)
	{
	fprintf (f, "s(core)    = " scoreFmt "\n",  io->s);
	fprintf (f, "  start1   = " unsposFmt "\n", io->start1);
	fprintf (f, "  stop1    = " unsposFmt "\n", io->stop1);
	fprintf (f, "  start2   = " unsposFmt "\n", io->start2);
	fprintf (f, "  stop2    = " unsposFmt "\n", io->stop2);
//	fprintf (f, "  script   = %p\n",            io->script);
	}

#endif // snoopAlignioOutput OR snoopEditScripts

//----------
//
// score_alignment--
//	Determine the score of gapped alignment in two subsequences.
//
// Note that this is generally used only after an alignment has been modified.
// The gapped_extend() produces the same alignment score as the alignment is
// found.
//
//----------
//
// Arguments:
//	scoreset*	scoring:	The scoring scheme to use.
//	u8*			seq1:		The first sequence.
//	unspos 		pos1:		The subsequence start position in seq1 (origin-0).
//	u8*			seq2:		The second sequence.
//	unspos 		pos2:		The subsequence start position in seq2 (origin-0).
//	editscript* s:			The script describing the alignment.
//
// Returns:
//	The alignment's score.
//
//----------

score score_alignment
   (scoreset*	scoring,
	u8*			seq1,
	unspos		pos1,
	u8*			seq2,
	unspos		pos2,
	editscript* script)
	{
	u8*			s1 = seq1 + pos1;
	u8*			s2 = seq2 + pos2;
	u8*			stop;
	u32			opIx;
	editop		op;
	u32			rpt;
	score		similarity = 0;

	for (opIx=0 ; opIx<script->len ; opIx++)
		{
		// score s = similarity;

		op  = script->op[opIx];
		rpt = edit_op_repeat(op);
		if (rpt == 0) continue;
		op  = edit_op_operation(op);
		switch (op)
			{
			case editopSub:
				stop = s1 + rpt;
				while (s1 < stop)
					similarity += scoring->sub[*(s1++)][*(s2++)];
				//fprintf (stderr, "match " unsposFmt " -> " scoreFmt "\n", rpt, similarity - s);
				break;
			case editopIns:
				similarity -= scoring->gapOpen + (rpt * scoring->gapExtend);
				s2 += rpt;
				//fprintf (stderr, "insert " unsposFmt " -> " scoreFmt "\n", rpt, similarity - s);
				break;
			case editopDel:
				similarity -= scoring->gapOpen + (rpt * scoring->gapExtend);
				s1 += rpt;
				//fprintf (stderr, "delete " unsposFmt " -> " scoreFmt "\n", rpt, similarity - s);
				break;
			}

		}

	return similarity;
	}

//----------
//
// count_paired_bases--
//	Count the number of paired bases in an alignment.
//
//----------
//
// Arguments:
//	galign*	mp:	The MSP that was used to anchor the alignment.
//
// Returns:
//	The number of paired bases.
//
//----------

static u64 count_paired_bases
   (galign*		mp)
	{
	aliseg*		bp;
	u64			pairedBases;

	pairedBases = 0;
	for (bp=mp->firstSeg ; bp!=NULL ; bp=bp->nextSeg)
		{ if (bp->type == diagSeg) pairedBases += bp->e1+1 - bp->b1; }

	return pairedBases;
	}

//----------
//
// warn_for_paired_bases_limit--
//	Tell the user that this query exceeded the limit for paired bases.
//
//----------
//
// Arguments:
//	seq*	seq2:				The query sequence we were aligning.
//	u64		maxPairedBases:		(same meaning as for gapped_extend)
//	int		overlyPairedKeep:	(same meaning as for gapped_extend)
//
// Returns:
//	(nothing)
//
//----------

static void warn_for_paired_bases_limit
   (seq*			seq2,
	u64				maxPairedBases,
	int				overlyPairedKeep)
	{
	static _Thread_local int		firstReport = true;
	seqpartition*	sp2 = &seq2->partition;
	char*			name2;
	char			strand;

	if      (sp2->p != NULL)     name2 = "seq2"; // (seq2 is partitioned)
	else if (seq2->useFullNames) name2 = seq2->header;
	else                         name2 = seq2->shortHeader;

	strand = ((seq2->revCompFlags & rcf_rev) == 0)? '+' : '-';

	fprintf (stderr, "WARNING. Query %s (%c strand) contains more than %s paired bases.\n",
					 name2, strand, commatize(maxPairedBases));

	if (firstReport)
		{
		if (overlyPairedKeep)
			fprintf (stderr, "Any gapped alignments already found for this query/strand are reported but the\n"
                             "query/strand is not processed further.\n");
		else
			fprintf (stderr, "All gapped alignments for this query/strand are discarded and the query/strand\n"
                             "is not processed further.\n");
		firstReport = false;
		}
	}

//----------
//
// gapped_extend_zero_stats--
//	Clear the statistics for this module.
//
//----------
//
// Arguments:
//	(none)
//
// Returns:
//	(nothing)
//
//----------

void gapped_extend_zero_stats
   (void)
	{
	dbg_timing_set_stat (numExtensions, 0);

#ifdef collect_stats

	// set 'em en masse to zero

	memset (&gappedExtendStats, 0, sizeof(gappedExtendStats));

	// set any values that might be floating point to zero (fp bit pattern for
	// zero may not be all-bits-zero)

	gapped_extend_set_stat (totalPeakScore, 0);

#endif // collect_stats
	}

//----------
//
// gapped_extend_show_stats--
//	Show the statistics that have been collected for this module.
//
//----------
//
// Arguments:
//	FILE*		f:	The file to print the stats to.
//
// Returns:
//	(nothing)
//
//----------

void gapped_extend_show_stats
   (arg_dont_complain(FILE* f))
	{
	dbg_timing_report_stat (numExtensions, "gapped extensions");

#ifdef collect_stats
	if (f == NULL) return;
	fprintf (f, " number of anchors: %s\n", commatize(gappedExtendStats.numAnchors));
	fprintf (f, "  anchors >= %2d bp: %s\n", anchorPeakLen, commatize(gappedExtendStats.numPeaks));
	if (gappedExtendStats.numPeaks > 0)
		fprintf (f, "average peak score: %.1f\n", ((float)gappedExtendStats.totalPeakScore) / gappedExtendStats.numPeaks);
	fprintf (f, "  anchors extended: %s\n", commatize(gappedExtendStats.numAnchorsExtended));
	fprintf (f, " gapped extensions: %s\n", commatize(gappedExtendStats.numExtensions));
	fprintf (f, "  DP cells visited: %s\n", commatize(gappedExtendStats.dpCellsVisited));
	if (gappedExtendStats.numExtensions > 0)
		fprintf (f, "DP cells/extension: %s\n", commatize((2*gappedExtendStats.dpCellsVisited+gappedExtendStats.numExtensions)/(2*gappedExtendStats.numExtensions)));
	fprintf (f, "       max DP rows: %s\n", commatize(gappedExtendStats.maxDpRows));
	fprintf (f, "    max DP columns: %s\n", commatize(gappedExtendStats.maxDpColumns));

	if (gappedExtendStats.zallocCallsA != 0)
		fprintf (f, "    zalloc calls A: %s (%s bytes per)\n",
		            commatize(gappedExtendStats.zallocCallsA),
		            commatize((gappedExtendStats.zallocTotalA + gappedExtendStats.zallocCallsA/2) / gappedExtendStats.zallocCallsA));
		fprintf (f, "    zalloc total A: %s\n", commatize(gappedExtendStats.zallocTotalA));

	if (gappedExtendStats.zallocCallsB != 0)
		fprintf (f, "    zalloc calls B: %s (%s bytes per)\n",
		            commatize(gappedExtendStats.zallocCallsB),
		            commatize((gappedExtendStats.zallocTotalB + gappedExtendStats.zallocCallsB/2) / gappedExtendStats.zallocCallsB));
		fprintf (f, "    zalloc total B: %s\n", commatize(gappedExtendStats.zallocTotalB));

	fprintf (f, "-------------------\n");
#endif // collect_stats
	}

void gapped_extend_generic_stats
   (arg_dont_complain(FILE* f),
    arg_dont_complain(void (*func) (FILE*, const char*, ...)))
	{
#ifdef collect_stats
	if (f == NULL) return;
	(*func) (f, "num_anchors=%" PRId64 "\n", gappedExtendStats.numAnchors);
#endif // collect_stats
	}

//----------
//
// report_gapped_extend_types--
//	Report the sizes (in bytes) of data types relevant to this module.
//
//----------
//
// Arguments:
//	FILE*	f:			The file to write to.
//
// Returns:
//	(nothing)
//
//----------

void report_gapped_extend_types
   (FILE*	f)
	{
	fprintf (f,"size of galign      is %d\n",  (int) sizeof(galign));
	fprintf (f,"size of alignio     is %d\n",  (int) sizeof(alignio));
	}

//=============================================================================
// v4.1: Exact Wave-Parallel Speculative + DP-Envelope-Verified Gapped Extend
//=============================================================================

void gapped_extend_tls_cleanup(void)
	{
	if (tls_spec_tb != NULL)
		{
		free_traceback(tls_spec_tb);
		tls_spec_tb       = NULL;
		tls_spec_tb_bytes = 0;
		}
	free_traceback_rows();
	free_segment_batches();
	if (tls_soa16.cap > 0)
		{
		free(tls_soa16.cc0); free(tls_soa16.dd0);
		free(tls_soa16.cc1); free(tls_soa16.dd1);
		free(tls_soa16.mask);
		memset(&tls_soa16, 0, sizeof(tls_soa16));
		}
	if (tls_soa32.cap > 0)
		{
		free(tls_soa32.cc0); free(tls_soa32.dd0);
		free(tls_soa32.cc1); free(tls_soa32.dd1);
		memset(&tls_soa32, 0, sizeof(tls_soa32));
		}
	tls_sub32_scoring = NULL;
	tls_sub32_ok      = 0;
	}

static inline tback* ensure_tls_spec_tb(u32 tb_bytes)
	{
	if (tb_bytes == 0u) tb_bytes = 80u * 1024u * 1024u;
	if (tls_spec_tb == NULL || tls_spec_tb_bytes != tb_bytes)
		{
		if (tls_spec_tb != NULL) free_traceback(tls_spec_tb);
		tls_spec_tb       = new_traceback(tb_bytes);
		tls_spec_tb_bytes = tb_bytes;
		}
	return tls_spec_tb;
	}

typedef struct
	{
	seq*          seq1;
	seq*          seq2;
	scoreset*     scoring;
	segtable*     anchors;
	_Atomic u32   next_ix;
	} GeRtpMtCtx;

static void ge_rtp_mt_worker(int tid, int nth, void* _arg)
	{
	(void)tid; (void)nth;
	GeRtpMtCtx* c = (GeRtpMtCtx*)_arg;
	const u32 n = c->anchors->len;
	u8* v1 = c->seq1->v;
	u8* v2 = c->seq2->v;
	scoreset* sc = c->scoring;
	segment* segs = c->anchors->seg;

	for (;;)
		{
		u32 b = atomic_fetch_add_explicit(&c->next_ix, 256u, memory_order_relaxed);
		if (b >= n) break;
		u32 e = (b + 256u < n) ? (b + 256u) : n;
		for (u32 ix = b; ix < e; ix++)
			{
			segment* seg = &segs[ix];
			unspos peak = segment_peak(v1 + seg->pos1, v2 + seg->pos2, seg->length, sc);
			seg->pos1   += peak;
			seg->pos2   += peak;
			seg->length  = 0;
			}
		}
	}

void reduce_to_points_mt
   (seq*            seq1,
	seq*            seq2,
	scoreset*       scoring,
	segtable*       anchors,
	GeParallelRunFn run_fn,
	int             nth)
	{
#ifdef collect_stats
	reduce_to_points(seq1, seq2, scoring, anchors);
	return;
#else
	if (anchors == NULL || anchors->len < 1024u || nth <= 1 || run_fn == NULL || gapped_extend_dbgShowAnchors)
		{
		reduce_to_points(seq1, seq2, scoring, anchors);
		return;
		}
	GeRtpMtCtx ctx;
	ctx.seq1    = seq1;
	ctx.seq2    = seq2;
	ctx.scoring = scoring;
	ctx.anchors = anchors;
	atomic_init(&ctx.next_ix, 0u);
	int use_nth = (anchors->len / 512u < (u32)nth) ? (int)(anchors->len / 512u) : nth;
	if (use_nth < 2) use_nth = 2;
	run_fn(ge_rtp_mt_worker, &ctx, use_nth);
#endif
	}

#define GE_ACC_BIN_SHIFT 14u /* 16384 bp per vertical row bin */

typedef struct
	{
	unspos  b1, e1, b2, e2;
	int64_t d_min, d_max;
	} GeAccBox;

typedef struct
	{
	u32 box_id;
	u32 next;
	} GeAccLink;

typedef struct
	{
	u32        n_bins;
	u32*       bin_head;
	GeAccBox*  boxes;
	u32        n_boxes;
	u32        cap_boxes;
	GeAccLink* links;
	u32        n_links;
	u32        cap_links;
	} GeAccBoxIdx;

static void ge_acc_init(GeAccBoxIdx* idx, unspos len1, u32 est_boxes)
	{
	idx->n_bins   = ((u32)(len1 >> GE_ACC_BIN_SHIFT)) + 4u;
	idx->bin_head = (u32*)malloc((size_t)idx->n_bins * sizeof(u32));
	if (!idx->bin_head) suicide("ge_acc_init bin_head out of memory");
	memset(idx->bin_head, 0xFF, (size_t)idx->n_bins * sizeof(u32));

	idx->cap_boxes = (est_boxes < 256u) ? 256u : est_boxes;
	idx->boxes     = (GeAccBox*)malloc((size_t)idx->cap_boxes * sizeof(GeAccBox));
	if (!idx->boxes) suicide("ge_acc_init boxes out of memory");
	idx->n_boxes   = 0u;

	idx->cap_links = idx->cap_boxes * 2u;
	idx->links     = (GeAccLink*)malloc((size_t)idx->cap_links * sizeof(GeAccLink));
	if (!idx->links) suicide("ge_acc_init links out of memory");
	idx->n_links   = 0u;
	}

static void ge_acc_free(GeAccBoxIdx* idx)
	{
	free(idx->bin_head); idx->bin_head = NULL;
	free(idx->boxes);    idx->boxes    = NULL;
	free(idx->links);    idx->links    = NULL;
	}

static void ge_acc_insert_ribbon(GeAccBoxIdx* idx, unspos b1, unspos e1, unspos b2, unspos e2, int64_t d_min, int64_t d_max)
	{
	if (idx->n_boxes >= idx->cap_boxes)
		{
		idx->cap_boxes *= 2u;
		idx->boxes = (GeAccBox*)realloc(idx->boxes, (size_t)idx->cap_boxes * sizeof(GeAccBox));
		if (!idx->boxes) suicide("ge_acc_insert realloc boxes");
		}
	u32 bid = idx->n_boxes++;
	idx->boxes[bid].b1    = b1;
	idx->boxes[bid].e1    = e1;
	idx->boxes[bid].b2    = b2;
	idx->boxes[bid].e2    = e2;
	idx->boxes[bid].d_min = d_min;
	idx->boxes[bid].d_max = d_max;

	u32 bin0 = (u32)(b1 >> GE_ACC_BIN_SHIFT);
	u32 bin1 = (u32)(e1 >> GE_ACC_BIN_SHIFT);
	if (bin1 >= idx->n_bins) bin1 = idx->n_bins - 1u;
	u32 need_links = (bin1 >= bin0) ? (bin1 - bin0 + 1u) : 1u;
	if (idx->n_links + need_links > idx->cap_links)
		{
		while (idx->n_links + need_links > idx->cap_links) idx->cap_links *= 2u;
		idx->links = (GeAccLink*)realloc(idx->links, (size_t)idx->cap_links * sizeof(GeAccLink));
		if (!idx->links) suicide("ge_acc_insert realloc links");
		}
	for (u32 b = bin0; b <= bin1; b++)
		{
		u32 lid = idx->n_links++;
		idx->links[lid].box_id = bid;
		idx->links[lid].next   = idx->bin_head[b];
		idx->bin_head[b]       = lid;
		}
	}

static inline GeAccBox ge_make_ribbon_box(const galign* mp)
	{
	GeAccBox bx;
	bx.b1    = mp->pos1;
	bx.e1    = mp->end1;
	bx.b2    = mp->pos2;
	bx.e2    = mp->end2;
	bx.d_min = (int64_t)mp->pos1 - (int64_t)mp->pos2;
	bx.d_max = bx.d_min;
	for (const aliseg* bp = mp->firstSeg; bp != NULL; bp = bp->nextSeg)
		{
		int64_t lo = (int64_t)bp->b1 - (int64_t)bp->e2;
		int64_t hi = (int64_t)bp->e1 - (int64_t)bp->b2;
		if (lo < bx.d_min) bx.d_min = lo;
		if (hi > bx.d_max) bx.d_max = hi;
		if (bp == mp->lastSeg) break;
		}
	bx.d_min -= 8;
	bx.d_max += 8;
	return bx;
	}

static inline int ge_wave_boxes_intersect
   (const GeAccBox* boxes, u32 n_boxes,
	unspos b1, unspos e1, unspos b2, unspos e2, int64_t d_min, int64_t d_max)
	{
	for (u32 i = 0; i < n_boxes; i++)
		{
		const GeAccBox* bx = &boxes[i];
		if (bx->b1 <= e1 && bx->e1 >= b1 && bx->b2 <= e2 && bx->e2 >= b2 &&
		    bx->d_min <= d_max && bx->d_max >= d_min)
			return 1;
		}
	return 0;
	}

static inline int ge_acc_contains_pt(const GeAccBoxIdx* idx, unspos p1, unspos p2)
	{
	if (idx->n_boxes == 0u) return 0;
	u32 b = (u32)(p1 >> GE_ACC_BIN_SHIFT);
	if (b >= idx->n_bins) return 0;
	const int64_t pd       = (int64_t)p1 - (int64_t)p2;
	const GeAccBox*  boxes = idx->boxes;
	const GeAccLink* links = idx->links;
	for (u32 lid = idx->bin_head[b]; lid != 0xFFFFFFFFu; lid = links[lid].next)
		{
		const GeAccBox* bx = &boxes[links[lid].box_id];
		if (bx->b1 <= p1 && p1 <= bx->e1 && bx->b2 <= p2 && p2 <= bx->e2 &&
		    bx->d_min <= pd && pd <= bx->d_max)
			return 1;
		}
	return 0;
	}

static inline int ge_acc_intersects_ribbon(const GeAccBoxIdx* idx, unspos b1, unspos e1, unspos b2, unspos e2, int64_t d_min, int64_t d_max)
	{
	if (idx->n_boxes == 0u) return 0;
	u32 bin0 = (u32)(b1 >> GE_ACC_BIN_SHIFT);
	u32 bin1 = (u32)(e1 >> GE_ACC_BIN_SHIFT);
	if (bin0 >= idx->n_bins) return 0;
	if (bin1 >= idx->n_bins) bin1 = idx->n_bins - 1u;
	const GeAccBox*  boxes = idx->boxes;
	const GeAccLink* links = idx->links;
	for (u32 b = bin0; b <= bin1; b++)
		{
		for (u32 lid = idx->bin_head[b]; lid != 0xFFFFFFFFu; lid = links[lid].next)
			{
			const GeAccBox* bx = &boxes[links[lid].box_id];
			if (bx->b1 <= e1 && bx->e1 >= b1 && bx->b2 <= e2 && bx->e2 >= b2 &&
			    bx->d_min <= d_max && bx->d_max >= d_min)
				return 1;
			}
		}
	return 0;
	}

static void ydrop_align_spec_unconstrained
   (alignio* io,
	unspos*  out_b1,
	unspos*  out_e1,
	unspos*  out_b2,
	unspos*  out_e2,
	int64_t* out_dmin,
	int64_t* out_dmax,
	int*     out_trunc)
	{
	unspos      anchor1 = io->anchor1;
	unspos      anchor2 = io->anchor2;
	unspos      end1, end2;
	score       scoreLeft, scoreRight;
	editscript* script;
	editscript* scriptRight;
	u32         op;

	tls_spec_mode      = 1;
	tls_spec_truncated = 0;

	script = reset_tls_edit_script(&tls_spec_es_left);
	scoreLeft = ydrop_one_sided_align(io, /*reverse*/ true,
	                                  io->rev1 + io->len1 - anchor1 - 2,
	                                  io->rev2 + io->len2 - anchor2 - 2,
	                                  (anchor1 + 1) - io->low1,
	                                  (anchor2 + 1) - io->low2,
	                                  io->trimToPeak,
	                                  &script, &end1, &end2);
	tls_spec_es_left = script;
	unspos  rev_max_row  = tls_env_max_row;
	unspos  rev_max_ry   = tls_env_max_ry;
	int64_t rev_min_reld = tls_env_min_reld;
	int64_t rev_max_reld = tls_env_max_reld;
	io->start1 = anchor1 + 1 - end1;
	io->start2 = anchor2 + 1 - end2;

	scriptRight = reset_tls_edit_script(&tls_spec_es_right);
	scoreRight = ydrop_one_sided_align(io, /*reverse*/ false,
	                                   io->seq1 + anchor1,
	                                   io->seq2 + anchor2,
	                                   io->high1 - (anchor1 + 1),
	                                   io->high2 - (anchor2 + 1),
	                                   io->trimToPeak,
	                                   &scriptRight, &end1, &end2);
	tls_spec_es_right = scriptRight;
	unspos  fwd_max_row  = tls_env_max_row;
	unspos  fwd_max_ry   = tls_env_max_ry;
	int64_t fwd_min_reld = tls_env_min_reld;
	int64_t fwd_max_reld = tls_env_max_reld;
	io->stop1 = anchor1 + end1;
	io->stop2 = anchor2 + end2;

	tls_spec_mode = 0;
	*out_trunc    = tls_spec_truncated;

	edit_script_reverse(scriptRight);
	edit_script_append(&script, scriptRight);
	tls_spec_es_left = script;

	io->s      = scoreRight + scoreLeft;
	io->script = script;

	if (io->script->len != 0)
		{
		op = edit_op_operation(io->script->op[0]);
		if (op != editopSub) lop_initial_indels(io);
		op = edit_op_operation(io->script->op[io->script->len - 1]);
		if (op != editopSub) lop_final_indels(io);
		}

	const unspos pad = 8u;
	unspos b1 = (anchor1 > rev_max_row + pad) ? (anchor1 - rev_max_row - pad) : 0u;
	unspos b2 = (anchor2 > rev_max_ry  + pad) ? (anchor2 - rev_max_ry  - pad) : 0u;
	if (b1 < io->low1) b1 = io->low1;
	if (b2 < io->low2) b2 = io->low2;

	uint64_t e1_64 = (uint64_t)anchor1 + (uint64_t)fwd_max_row + (uint64_t)pad;
	uint64_t e2_64 = (uint64_t)anchor2 + (uint64_t)fwd_max_ry  + (uint64_t)pad;
	unspos max1 = (io->high1 > 0u) ? (io->high1 - 1u) : 0u;
	unspos max2 = (io->high2 > 0u) ? (io->high2 - 1u) : 0u;
	unspos e1 = (e1_64 >= (uint64_t)max1) ? max1 : (unspos)e1_64;
	unspos e2 = (e2_64 >= (uint64_t)max2) ? max2 : (unspos)e2_64;

	if (io->script->len != 0 && io->start1 <= io->stop1 && io->start2 <= io->stop2)
		{
		if (io->start1 < b1) b1 = io->start1;
		if (io->stop1  > e1) e1 = io->stop1;
		if (io->start2 < b2) b2 = io->start2;
		if (io->stop2  > e2) e2 = io->stop2;
		}

	const int64_t anchor_d = (int64_t)anchor1 - (int64_t)anchor2;
	int64_t r_dmin = anchor_d - rev_max_reld - (int64_t)pad;
	int64_t r_dmax = anchor_d - rev_min_reld + (int64_t)pad;
	int64_t f_dmin = anchor_d + fwd_min_reld - (int64_t)pad;
	int64_t f_dmax = anchor_d + fwd_max_reld + (int64_t)pad;

	*out_b1   = b1;
	*out_e1   = e1;
	*out_b2   = b2;
	*out_e2   = e2;
	*out_dmin = (r_dmin < f_dmin) ? r_dmin : f_dmin;
	*out_dmax = (r_dmax > f_dmax) ? r_dmax : f_dmax;
	}

typedef struct
	{
	alignio io;
	unspos  env_b1, env_e1, env_b2, env_e2;
	int64_t env_dmin, env_dmax;
	uint8_t dead;
	uint8_t deferred;
	uint8_t trunc;
	uint8_t discard;
	} GeSpecSlot;

typedef struct
	{
	seq*         seq1;
	u8*          rev1;
	seq*         seq2;
	u8*          rev2;
	scoreset*    scoring;
	score        yDrop;
	int          trimToPeak;
	int          allBounds;
	score        thresh_s;
	u32          tb_bytes;
	galign**     msp;
	u32          w_beg;
	u32          w_len;
	u32          chunk_sz;
	GeSpecSlot*  slots;
	_Atomic u32  next_k;
	} GeWaveMtCtx;

static void ge_wave_mt_worker(int tid, int nth, void* _arg)
	{
	(void)tid; (void)nth;
	GeWaveMtCtx* c = (GeWaveMtCtx*)_arg;
	tback* my_tb = ensure_tls_spec_tb(c->tb_bytes);
	seq* seq1 = c->seq1;
	seq* seq2 = c->seq2;
	seqpartition* sp1 = &seq1->partition;
	seqpartition* sp2 = &seq2->partition;
	const u32 w_len = c->w_len;
	const u32 csz   = c->chunk_sz;

	for (;;)
		{
		u32 k0 = atomic_fetch_add_explicit(&c->next_k, csz, memory_order_relaxed);
		if (k0 >= w_len) break;
		u32 k1 = (k0 + csz < w_len) ? (k0 + csz) : w_len;

		for (u32 k = k0; k < k1; k++)
			{
			GeSpecSlot* sl = &c->slots[k];
			if (sl->dead || sl->deferred) continue;

			galign* mp = c->msp[c->w_beg + k];
			alignio* wio = &sl->io;
			wio->seq1       = seq1->v;
			wio->seq2       = seq2->v;
			wio->rev1       = c->rev1;
			wio->rev2       = c->rev2;
			wio->low1       = 0;
			wio->len1       = wio->high1 = seq1->len;
			wio->low2       = 0;
			wio->len2       = wio->high2 = seq2->len;
			wio->anchor1    = mp->pos1;
			wio->anchor2    = mp->pos2;
			wio->hspId      = mp->hspId;
			wio->scoring    = c->scoring;
			wio->yDrop      = c->yDrop;
			wio->trimToPeak = c->trimToPeak;
			wio->tb         = my_tb;
			wio->script     = NULL;

			if (sp1->p != NULL)
				{
				partition* p1 = lookup_partition(seq1, wio->anchor1);
				wio->low1  = p1->sepBefore + 1;
				wio->high1 = p1->sepAfter;
				}
			if (sp2->p != NULL)
				{
				partition* p2 = lookup_partition(seq2, wio->anchor2);
				wio->low2  = p2->sepBefore + 1;
				wio->high2 = p2->sepAfter;
				}
			if (seq2->choresFile != NULL)
				{
				interval tInt = seq2->chore.targetInterval;
				interval qInt = seq2->chore.queryInterval;
				if (tInt.s > wio->low1)  wio->low1  = tInt.s;
				if (tInt.e < wio->high1) wio->high1 = tInt.e;
				if (qInt.s > wio->low2)  wio->low2  = qInt.s;
				if (qInt.e < wio->high2) wio->high2 = qInt.e;
				}

			int trunc = 0;
			ydrop_align_spec_unconstrained(wio, &sl->env_b1, &sl->env_e1, &sl->env_b2, &sl->env_e2,
			                               &sl->env_dmin, &sl->env_dmax, &trunc);
			sl->trunc   = (uint8_t)trunc;
			sl->discard = 0u;
			if (trunc)
				{
				wio->script = NULL;
				}
			else if (wio->script == NULL || wio->script->len == 0 || ((!c->allBounds) && (wio->s < c->thresh_s)))
				{
				wio->script = NULL;
				sl->discard = 1u;
				}
			else
				{
				wio->script = edit_script_copy(wio->script);
				}
			}
		}
	}

alignel* gapped_extend_mt_exact
   (seq*            seq1,
	u8*             rev1,
	seq*            seq2,
	u8*             rev2,
	int             inhibitTrivial,
	scoreset*       scoring,
	segtable*       anchors,
	tback*          tb,
	u32             tb_bytes,
	int             allBounds,
	score           yDrop,
	int             trimToPeak,
	sthresh         scoreThresh,
	u64             maxPairedBases,
	int             overlyPairedWarn,
	int             overlyPairedKeep,
	GeParallelRunFn run_fn,
	int             nth)
	{
#ifdef collect_stats
	return gapped_extend(seq1, rev1, seq2, rev2, inhibitTrivial, scoring, anchors,
	                     tb ? tb : ensure_tls_spec_tb(tb_bytes), allBounds, yDrop, trimToPeak,
	                     scoreThresh, maxPairedBases, overlyPairedWarn, overlyPairedKeep);
#else
	tback* main_tb = (tb != NULL) ? tb : ensure_tls_spec_tb(tb_bytes);
	if (anchors == NULL || anchors->len < 32u || nth <= 1 || run_fn == NULL ||
	    maxPairedBases > 0 || scoreThresh.t != 'S' ||
	    gapped_extend_dbgAllowBatches || gapped_extend_verbosity != 0 ||
	    gapped_extend_dbgAnchorsProgress != 0 || gapped_extend_dbgShowIdentity != 0)
		{
		return gapped_extend(seq1, rev1, seq2, rev2, inhibitTrivial, scoring, anchors,
		                     main_tb, allBounds, yDrop, trimToPeak, scoreThresh,
		                     maxPairedBases, overlyPairedWarn, overlyPairedKeep);
		}

	seqpartition* sp1 = &seq1->partition;
	seqpartition* sp2 = &seq2->partition;
	partition*    p1;
	partition*    p2;
	galign**      msp;
	alignel*      a;
	score         s;
	alignio       io;
	galign*       mp;
	galign*       mpNext;
	galign*       orderBegInc = NULL;
	galign*       orderEndDec = NULL;
	alignel*      head = NULL;
	alignel*      last = NULL;
	aliseg*       bp;
	aliseg*       bq;
	u32           partIx, freeSlot;
	unspos        pos1, pos2, len1, len2;
	int           partitionedTriviality, delayedCheckForTrivial;
	int           trivialPartIx = -1;
	sbtable*      segBatches;

	seg_arena_reset(&tls_seg_arena);
	tls_seg_arena.active = 1;
	sp_idx_init(&tls_sp_idx, seq1->len, anchors->len);

	segBatches = batched_segments(anchors, NULL);
	if ((sp1->p == NULL) || (sp2->p == NULL))
		msp = init_from_anchors(anchors, 1);
	else
		{
		u32 numExtraSlots = sp1->len;
		if (sp2->len < numExtraSlots) numExtraSlots = sp2->len;
		msp = init_from_anchors(anchors, numExtraSlots);
		}

	io.seq1       = seq1->v;
	io.seq2       = seq2->v;
	io.rev1       = rev1;
	io.rev2       = rev2;
	io.low1       = 0; io.len1 = io.high1 = seq1->len;
	io.low2       = 0; io.len2 = io.high2 = seq2->len;
	io.scoring    = scoring;
	io.yDrop      = yDrop;
	io.trimToPeak = trimToPeak;
	io.tb         = main_tb;

	partitionedTriviality  = false;
	delayedCheckForTrivial = ((inhibitTrivial) && ((sp1->p != NULL) || (sp2->p != NULL)));

	if ((sp1->p != NULL) && (sp2->p == NULL))
		{
		trivialPartIx = identical_partition_of_sequence(seq1, seq2);
		partitionedTriviality  = (trivialPartIx != -1);
		delayedCheckForTrivial = (inhibitTrivial) && (!partitionedTriviality);
		}
	else if ((sp1->p != NULL) && (sp2->p != NULL))
		{
		partitionedTriviality  = identical_partitioned_sequences(seq1, seq2);
		delayedCheckForTrivial = (inhibitTrivial) && (!partitionedTriviality);
		}

	if ((sp1->p == NULL) && (sp2->p == NULL) && (identical_sequences(seq1, seq2, scoring, &s)))
		{
		freeSlot = anchors->len;
		mp = msp[freeSlot];
		mp->pos1 = mp->pos2 = 0;
		mp->end1 = mp->end2 = seq1->len - 1;
		mp->leftAlign1 = mp->leftAlign2 = mp->rightAlign1 = mp->rightAlign2 = NULL;
		mp->leftSeg1   = mp->leftSeg2   = mp->rightSeg1   = mp->rightSeg2   = NULL;
		mp->firstSeg   = NULL;
		save_seg(mp, mp->pos1, mp->pos2, mp->end1, mp->end2);
		insert_align(mp, &orderBegInc, &orderEndDec);
		mp->lastSeg = mp->firstSeg;
		mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;
		a = mp->align = malloc_or_die("gapped_extend", sizeof(alignel));
		a->script = edit_script_new();
		edit_script_sub(&a->script, seq1->len);
		a->beg1 = a->beg2 = 1;
		a->end1 = a->end2 = seq1->len;
		a->seq1 = seq1->v;
		a->seq2 = seq2->v;
		a->s = (s < scoreThresh.s) ? scoreThresh.s : s;
		a->next = NULL;
		a->isTrivial = true;
		}
	else if ((partitionedTriviality) && (sp2->p == NULL))
		{
		freeSlot = anchors->len;
		p1 = &sp1->p[trivialPartIx];
		s = score_identical_partition_of(seq1, seq2, p1, scoring);
		mp = msp[freeSlot];
		mp->pos1 = p1->sepBefore + 1;
		mp->pos2 = 0;
		mp->end1 = p1->sepAfter  - 1;
		mp->end2 = seq2->len - 1;
		mp->leftAlign1 = mp->leftAlign2 = mp->rightAlign1 = mp->rightAlign2 = NULL;
		mp->leftSeg1   = mp->leftSeg2   = mp->rightSeg1   = mp->rightSeg2   = NULL;
		mp->firstSeg   = NULL;
		save_seg(mp, mp->pos1, mp->pos2, mp->end1, mp->end2);
		insert_align(mp, &orderBegInc, &orderEndDec);
		mp->lastSeg = mp->firstSeg;
		mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;
		a = mp->align = malloc_or_die("gapped_extend", sizeof(alignel));
		a->script = edit_script_new();
		edit_script_sub(&a->script, seq2->len);
		a->beg1 = p1->sepBefore + 2;
		a->beg2 = 1;
		a->end1 = p1->sepAfter;
		a->end2 = seq2->len;
		a->seq1 = seq1->v;
		a->seq2 = seq2->v;
		a->s = (s < scoreThresh.s) ? scoreThresh.s : s;
		a->next = NULL;
		a->isTrivial = true;
		}
	else if ((partitionedTriviality) && (sp2->p != NULL))
		{
		freeSlot = anchors->len;
		for (partIx = 0; partIx < sp1->len; partIx++)
			{
			p1 = &sp1->p[partIx];
			p2 = &sp2->p[partIx];
			s = score_identical_partition(seq1, seq2, p1, p2, scoring);
			mp = msp[freeSlot++];
			mp->pos1 = p1->sepBefore + 1;
			mp->pos2 = p2->sepBefore + 1;
			mp->end1 = p1->sepAfter  - 1;
			mp->end2 = p2->sepAfter  - 1;
			mp->leftAlign1 = mp->leftAlign2 = mp->rightAlign1 = mp->rightAlign2 = NULL;
			mp->leftSeg1   = mp->leftSeg2   = mp->rightSeg1   = mp->rightSeg2   = NULL;
			mp->firstSeg   = NULL;
			save_seg(mp, mp->pos1, mp->pos2, mp->end1, mp->end2);
			insert_align(mp, &orderBegInc, &orderEndDec);
			mp->lastSeg = mp->firstSeg;
			mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;
			a = mp->align = malloc_or_die("gapped_extend", sizeof(alignel));
			a->script = edit_script_new();
			edit_script_sub(&a->script, p1->sepAfter - (p1->sepBefore + 1));
			a->beg1 = p1->sepBefore + 2;
			a->beg2 = p2->sepBefore + 2;
			a->end1 = p1->sepAfter;
			a->end2 = p2->sepAfter;
			a->seq1 = seq1->v;
			a->seq2 = seq2->v;
			a->s = (s < scoreThresh.s) ? scoreThresh.s : s;
			a->next = NULL;
			a->isTrivial = true;
			}
		}

	const u32 n_anc   = segBatches->batch[0].end;
	const u32 max_wsz = 256u;
	GeSpecSlot* slots = (GeSpecSlot*)malloc((size_t)max_wsz * sizeof(GeSpecSlot));
	if (!slots) suicide("gapped_extend_mt_exact slots out of memory");
	GeAccBox wave_boxes[256];

	u32    dh_tag [4096];
	unspos dh_p1_a[4096];
	unspos dh_p1_b[4096];
	memset(dh_tag, 0, sizeof(dh_tag));
	u32 cur_wtag = 1u;

	u32 w_beg   = segBatches->batch[0].start;
	u32 wave_sz = (u32)nth * 4u;
	if (wave_sz < 64u) wave_sz = 64u;
	if (wave_sz > max_wsz) wave_sz = max_wsz;

	while (w_beg < n_anc)
		{
		u32 w_end = (w_beg + wave_sz < n_anc) ? (w_beg + wave_sz) : n_anc;
		u32 w_len = w_end - w_beg;

		cur_wtag++;
		if (cur_wtag == 0u) { memset(dh_tag, 0, sizeof(dh_tag)); cur_wtag = 1u; }

		u32 n_active_spec = 0u;
		for (u32 k = 0; k < w_len; k++)
			{
			galign* m0 = msp[w_beg + k];
			unspos a1 = m0->pos1, a2 = m0->pos2;
			slots[k].io.script = NULL;
			slots[k].dead      = 0u;
			slots[k].trunc     = 0u;
			slots[k].discard   = 0u;

			// Pre-bind exact read-only constraints from all previously committed waves in O(1) via tls_sp_idx!
			if (!msp_left_right(orderBegInc, m0))
				{
				slots[k].dead     = 1u;
				slots[k].deferred = 1u;
				continue;
				}
			slots[k].io.leftAlign  = m0->leftAlign1;
			slots[k].io.rightAlign = m0->rightAlign1;
			slots[k].io.leftSeg    = m0->leftSeg1;
			slots[k].io.rightSeg   = m0->rightSeg1;
			slots[k].io.anchor1    = a1;
			slots[k].io.anchor2    = a2;
			get_above_below(&slots[k].io, orderBegInc, orderEndDec);

			u32 dh = (((u32)((int32_t)a1 - (int32_t)a2)) >> 7) & 4095u;
			if (dh_tag[dh] == cur_wtag)
				{
				unspos pa = dh_p1_a[dh];
				unspos pb = dh_p1_b[dh];
				unspos da = (a1 >= pa) ? (a1 - pa) : (pa - a1);
				unspos db = (a1 >= pb) ? (a1 - pb) : (pb - a1);
				if (da <= 32768u || db <= 32768u)
					{
					slots[k].deferred = 1u;
					continue;
					}
				dh_p1_b[dh] = pa;
				dh_p1_a[dh] = a1;
				}
			else
				{
				dh_tag [dh] = cur_wtag;
				dh_p1_a[dh] = a1;
				dh_p1_b[dh] = a1;
				}
			slots[k].deferred = 0u;
			n_active_spec++;
			}

		if (n_active_spec >= 4u)
			{
			GeWaveMtCtx wctx;
			wctx.seq1       = seq1;
			wctx.rev1       = rev1;
			wctx.seq2       = seq2;
			wctx.rev2       = rev2;
			wctx.scoring    = scoring;
			wctx.yDrop      = yDrop;
			wctx.trimToPeak = trimToPeak;
			wctx.allBounds  = allBounds;
			wctx.thresh_s   = scoreThresh.s;
			wctx.tb_bytes   = tb_bytes;
			wctx.msp        = msp;
			wctx.w_beg      = w_beg;
			wctx.w_len      = w_len;
			wctx.chunk_sz   = 2u;
			wctx.slots      = slots;
			atomic_init(&wctx.next_k, 0u);

			int use_nth = nth;
			if ((u32)use_nth > (w_len + 1u) / 2u) use_nth = (int)((w_len + 1u) / 2u);
			if (use_nth < 2) use_nth = 2;
			run_fn(ge_wave_mt_worker, &wctx, use_nth);
			}
		else
			{
			for (u32 k = 0; k < w_len; k++) slots[k].deferred = 1u;
			}

		// Deterministic exact commit in strict decreasing-score anchor order:
		// Only needs to verify against wave_boxes[0 .. n_wave_acc-1] accepted within THIS wave!
		u32 n_wave_acc = 0u;
		for (u32 k = 0; k < w_len; k++)
			{
			GeSpecSlot* sl = &slots[k];
			if (sl->dead) continue;
			mp = msp[w_beg + k];

			if (!sl->deferred && !sl->trunc &&
			    !ge_wave_boxes_intersect(wave_boxes, n_wave_acc,
			                             sl->env_b1, sl->env_e1, sl->env_b2, sl->env_e2,
			                             sl->env_dmin, sl->env_dmax))
				{
				if (sl->discard || sl->io.script == NULL || sl->io.script->len == 0)
					{
					if (sl->io.script != NULL)
						{
						free_if_valid("commit spec empty script", sl->io.script);
						sl->io.script = NULL;
						}
					continue;
					}

				mp->align = format_alignment(&sl->io, mp);
				sl->io.script = NULL; // ownership transferred to mp->align->script
				mp->pos1  = sl->io.start1;
				mp->pos2  = sl->io.start2;
				mp->end1  = sl->io.stop1;
				mp->end2  = sl->io.stop2;

				if (mp->firstSeg == NULL)
					{
					free_align_list(mp->align);
					mp->align = NULL;
					continue;
					}

				mp->lastSeg = mp->firstSeg->prevSeg;
				mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;

				if ((!allBounds) && (mp->align->s < scoreThresh.s))
					{
					free_align_list(mp->align);
					mp->align = NULL;
					continue;
					}

				align_left_right(orderBegInc, mp);
				insert_align(mp, &orderBegInc, &orderEndDec);
				wave_boxes[n_wave_acc++] = ge_make_ribbon_box(mp);
				continue;
				}

			// Exact sequential execution when deferred, truncated, or intersecting a same-wave alignment!
			if (sl->io.script != NULL)
				{
				free_if_valid("fallback spec script", sl->io.script);
				sl->io.script = NULL;
				}

			if (!msp_left_right(orderBegInc, mp))
				continue;

			io.leftAlign  = mp->leftAlign1;
			io.rightAlign = mp->rightAlign1;
			io.leftSeg    = mp->leftSeg1;
			io.rightSeg   = mp->rightSeg1;
			io.anchor1    = mp->pos1;
			io.anchor2    = mp->pos2;
			io.hspId      = mp->hspId;
			get_above_below(&io, orderBegInc, orderEndDec);

			io.low1 = 0; io.high1 = seq1->len;
			io.low2 = 0; io.high2 = seq2->len;
			if (sp1->p != NULL)
				{
				p1 = lookup_partition(seq1, io.anchor1);
				io.low1  = p1->sepBefore + 1;
				io.high1 = p1->sepAfter;
				}
			if (sp2->p != NULL)
				{
				p2 = lookup_partition(seq2, io.anchor2);
				io.low2  = p2->sepBefore + 1;
				io.high2 = p2->sepAfter;
				}
			if (seq2->choresFile != NULL)
				{
				interval tInt = seq2->chore.targetInterval;
				interval qInt = seq2->chore.queryInterval;
				if (tInt.s > io.low1)  io.low1  = tInt.s;
				if (tInt.e < io.high1) io.high1 = tInt.e;
				if (qInt.s > io.low2)  io.low2  = qInt.s;
				if (qInt.e < io.high2) io.high2 = qInt.e;
				}

			ydrop_align(&io);
			mp->align = format_alignment(&io, mp);
			mp->pos1  = io.start1;
			mp->pos2  = io.start2;
			mp->end1  = io.stop1;
			mp->end2  = io.stop2;

			if (mp->firstSeg == NULL)
				{
				if (mp->align != NULL) { free_align_list(mp->align); mp->align = NULL; }
				continue;
				}

			mp->lastSeg = mp->firstSeg->prevSeg;
			mp->firstSeg->prevSeg = mp->lastSeg->nextSeg = NULL;

			if ((!allBounds) && (mp->align->s < scoreThresh.s))
				{
				free_align_list(mp->align);
				mp->align = NULL;
				continue;
				}

			align_left_right(orderBegInc, mp);
			insert_align(mp, &orderBegInc, &orderEndDec);
			wave_boxes[n_wave_acc++] = ge_make_ribbon_box(mp);
			}

		w_beg = w_end;
		}

	free(slots);

	for (mp = orderBegInc; mp != NULL; mp = mpNext)
		{
		mpNext = mp->next;
		if (mp->align->s < scoreThresh.s)
			goto mt_free_up_all;
		if ((inhibitTrivial) && (mp->align->isTrivial))
			goto mt_free_up_all;
		else if (delayedCheckForTrivial)
			{
			aliseg* seg = mp->firstSeg;
			char*   name1;
			char*   name2;
			if (mp->lastSeg != seg) goto mt_not_trivial;
			if (seg->type != diagSeg) goto mt_not_trivial;

			if (sp1->p == NULL)
				{
				name1 = seq1->header;
				len1  = seq1->trueLen;
				if ((name1 != NULL) && (name1[0] == '>'))
					name1 = skip_whitespace(name1 + 1);
				}
			else
				{
				p1    = lookup_partition(seq1, mp->pos1);
				name1 = &sp1->pool[p1->header];
				len1  = p1->trueLen;
				}
			if (sp2->p == NULL)
				{
				name2 = seq2->header;
				len2  = seq2->trueLen;
				if ((name2 != NULL) && (name2[0] == '>'))
					name2 = skip_whitespace(name2 + 1);
				}
			else
				{
				p2    = lookup_partition(seq2, mp->pos2);
				name2 = &sp2->pool[p2->header];
				len2  = p2->trueLen;
				}

			if (len1 != len2) goto mt_not_trivial;
			if (mp->end1 + 1 - mp->pos1 != len1) goto mt_not_trivial;
			if (strcmp(name1, name2) != 0) goto mt_not_trivial;
			for (pos1 = mp->pos1, pos2 = mp->pos2; pos1 <= mp->end1; pos1++, pos2++)
				{
				if (seq1->v[pos1] != seq2->v[pos2]) goto mt_not_trivial;
				}
			goto mt_free_up_all;
			}
	mt_not_trivial:
		if (head == NULL) head = last       = mp->align;
		             else last = last->next = mp->align;
		goto mt_free_up_segments;

	mt_free_up_all:
		free_align_list(mp->align);

	mt_free_up_segments:
		if (!tls_seg_arena.active)
			{
			for (bp = mp->firstSeg; bp != NULL; bp = bq)
				{ bq = bp->nextSeg; free_if_valid("gapped_extend seg", bp); }
			}
		}

	free_if_valid("gapped_extend (msp)", msp);
	tls_seg_arena.active = 0;
	tls_sp_idx.active    = 0;
	return head;
#endif
	}

