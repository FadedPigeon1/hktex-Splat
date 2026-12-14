"""Strongest-weight (top-30) contribution selection after the HKS tile emitter.

Main API: merge."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['ORIGIN', 'N'], do_not_specialize_on_alignment=['N'])
def merge(SEGMENT_OFF,SORTED_INDEX,REC_ENTRY,REC_WEIGHT,ACTIVE,STATE_ENTRY,STATE_WEIGHT,
          N,WIDTH:tl.constexpr,INNER:tl.constexpr,S:tl.constexpr,
          ORIGIN=0,RECORD_LIMIT:tl.constexpr=0,IDENTITY_INDEX:tl.constexpr=False):
    i=tl.program_id(0);pixel=tl.load(ACTIVE+i)
    begin=tl.load(SEGMENT_OFF+pixel)+ORIGIN;end=tl.load(SEGMENT_OFF+pixel+1)
    if IDENTITY_INDEX and RECORD_LIMIT > 0:
        if begin >= end:
            return
    lane=tl.arange(0,WIDTH)
    previous=lane<S
    old_entry=tl.load(STATE_ENTRY+pixel*S+lane,previous,2147483647)
    old_weight=tl.load(STATE_WEIGHT+pixel*S+lane,previous,0.)
    new_slot=lane-S;valid=(new_slot>=0)&(begin+new_slot<end)
    if RECORD_LIMIT>0:valid=valid&(new_slot<RECORD_LIMIT)
    # HKS records are already pixel segmented: their permutation is identity.
    # Reference renderers retain the explicit permutation by default.
    if IDENTITY_INDEX:
        record=begin+new_slot
    else:
        record=tl.load(SORTED_INDEX+begin+new_slot,valid,0)
    new_entry=tl.load(REC_ENTRY+record,valid,2147483647)
    new_weight=tl.load(REC_WEIGHT+record,valid,0.)
    entry=tl.where(previous,old_entry,new_entry)
    weight=tl.where(previous,old_weight,new_weight)
    # Nonnegative float weights sort by IEEE bits. Low bits impose the same
    # deterministic support-order ties as the old shader, across batches too.
    key=(weight.to(tl.uint32,bitcast=True).to(tl.uint64)<<32)|(
         0xffffffff-entry.to(tl.uint32)).to(tl.uint64)
    ordered=tl.sort(key,descending=True)
    selected=lane<INNER
    picked_entry=(0xffffffff-(ordered&0xffffffff).to(tl.uint32)).to(tl.int32)
    picked_weight=(ordered>>32).to(tl.uint32).to(tl.float32,bitcast=True)
    tl.store(STATE_ENTRY+pixel*S+lane,tl.where(selected,picked_entry,2147483647),lane<S)
    tl.store(STATE_WEIGHT+pixel*S+lane,tl.where(selected,picked_weight,0.),lane<S)
