"""IoRing's chunk bound is checked before the liburing probe: a zero chunk would
crash the first read in range(start, end, 0) and a negative multiple would make
every read report IO_ERROR with no chunk ever issued."""
import pytest

from omarchy_cluster import iobatch


@pytest.mark.parametrize("chunk", [0, -iobatch.ALIGN, -2 * iobatch.ALIGN])
def test_ioring_refuses_a_non_positive_chunk(chunk):
    with pytest.raises(ValueError):
        iobatch.IoRing(chunk=chunk)


def test_ioring_refuses_a_chunk_not_a_multiple_of_align():
    with pytest.raises(ValueError):
        iobatch.IoRing(chunk=iobatch.ALIGN // 2)
