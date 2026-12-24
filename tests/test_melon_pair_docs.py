"""`docs/m1-rdma.md` and its two neighbours stay true: the pair file in the guide validates, the numbers it quotes
are the code's, and every link it gives resolves inside the repo.

Nothing here touches a machine. The guide's own example is parsed by `melon_pair.validate`, and the links are read
from the files.
"""
import json
import re
from pathlib import Path

import pytest

from omarchy_cluster import melon_pair

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/m1-rdma.md"
NEIGHBOURS = [GUIDE, ROOT / "docs/mac-studio-spark-connectx.md", ROOT / "docs/thunderbolt-boltlink.md"]
LINK = re.compile(r"\]\(([^)]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.M)


def anchor(heading):
    """The GitHub anchor of a heading: lower case, punctuation dropped, spaces turned into hyphens."""
    return re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", heading.strip().lower()))


def test_the_pair_file_in_the_guide_validates():
    block = re.search(r"```json\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S).group(1)
    pair = melon_pair.validate(json.loads(block))
    assert pair["rank0"] == "mac" and pair["path_mtu"] == 1024
    assert melon_pair.sides(pair) == ("mac", "linux")


def test_the_linux_mtu_the_guide_asks_for_is_the_path_mtu_plus_the_overhead():
    assert "needs an MTU of %d or more" % (4096 + melon_pair.MTU_OVERHEAD) in GUIDE.read_text(encoding="utf-8")


def test_the_driver_the_guide_names_is_the_one_the_code_gates_on():
    assert melon_pair.MTU_VERSION == (0, 606)
    assert "0.606" in GUIDE.read_text(encoding="utf-8")


@pytest.mark.parametrize("doc", NEIGHBOURS, ids=lambda path: path.name)
def test_every_link_inside_the_repo_resolves(doc):
    for target in LINK.findall(doc.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:")):
            continue  # a link out of the repo is not this test's to check
        path, _, fragment = target.partition("#")
        resolved = (doc.parent / path).resolve() if path else doc
        if path:
            assert resolved.exists(), f"{doc.name} links to {target}, which is not in the repo"
        if fragment:
            headings = {anchor(heading) for heading in HEADING.findall(resolved.read_text(encoding="utf-8"))}
            assert fragment in headings, f"{doc.name} links to #{fragment}, which {resolved.name} does not have"
