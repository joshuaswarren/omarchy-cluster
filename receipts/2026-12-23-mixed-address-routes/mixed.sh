#!/bin/bash
# The three machines of receipts/2026-12-23-two-cables-one-network/chain.sh, with the wired network all three are on
# added as a bridge in a namespace of its own. Which connections work between a wired address and a cable's address?
#
#   unshare -Urnm bash mixed.sh        # no root; python3 and iproute2
#
# Touches nothing outside its own namespaces. Each line is one TCP connection: OK with the two addresses it ran
# between, or FAIL with the error.
set -u
PY=${PY:-python3}
H=$(cd "$(dirname "$0")" && pwd)
TCP=$H/../2026-12-23-two-cables-one-network/tcp.py
OUT=$(mktemp)
# /run belongs to the real root; cover it with a tmpfs that exists only in this private mount namespace.
mount -t tmpfs tmpfs /run && mkdir -p /run/netns || { echo "cannot make network namespaces here"; exit 9; }
for n in big mid lap sw; do ip netns add $n || exit 9; ip -n $n link set lo up; done
ip link add tb0 netns mid type veth peer name tb0 netns lap
ip link add tb1 netns mid type veth peer name tb0 netns big
ip -n sw link add br0 type bridge; ip -n sw link set br0 up
MID0=169.254.200.1; MID1=169.254.25.1; BIG=169.254.2.5; LAP=169.254.30.1
wired() { case $1 in big) echo 10.20.10.109;; mid) echo 10.20.10.218;; lap) echo 10.20.10.244;; esac; }
for n in big mid lap; do
  ip link add eth0 netns $n type veth peer name $n netns sw
  ip -n sw link set $n master br0; ip -n sw link set $n up
  ip -n $n addr add "$(wired $n)/24" dev eth0; ip -n $n link set eth0 up
done
ip -n mid addr add $MID0/16 dev tb0 noprefixroute; ip -n mid link set tb0 up
ip -n mid addr add $MID1/16 dev tb1 noprefixroute; ip -n mid link set tb1 up
ip -n mid route add 169.254.0.0/16 dev tb0 metric 101 src $MID0
ip -n mid route add 169.254.0.0/16 dev tb1 metric 102 src $MID1
ip -n big addr add $BIG/16 dev tb0; ip -n big link set tb0 up
ip -n lap addr add $LAP/16 dev tb0; ip -n lap link set tb0 up
# reverse-path filtering as read on the middle machine: 1 for "all", 2 (loose) on every interface
for n in big mid lap; do
  for c in default eth0 tb0; do ip netns exec $n sysctl -q -w net.ipv4.conf.$c.rp_filter=2; done
  ip netns exec $n sysctl -q -w net.ipv4.conf.all.rp_filter=1
done
ip netns exec mid sysctl -q -w net.ipv4.conf.tb1.rp_filter=2
A=${ARP_IGNORE:-0}
ip netns exec mid sysctl -q -w net.ipv4.conf.all.arp_ignore=$A net.ipv4.conf.tb0.arp_ignore=$A \
  net.ipv4.conf.tb1.arp_ignore=$A || { echo "cannot set arp_ignore to '$A' on mid"; exit 9; }
echo "mid arp_ignore $A"
sleep 1
echo "kernel $(uname -r)"
try() {  # try <label> <client ns> <server ns> <dest ip> [client args...]
  label=$1; cns=$2; sns=$3; dip=$4; shift 4
  : > "$OUT"
  ip netns exec "$sns" "$PY" -u "$TCP" serve 0.0.0.0 9100 > "$OUT" 2>&1 &
  spid=$!
  for _ in $(seq 100); do grep -q listening "$OUT" && break; sleep 0.1; done
  if ! grep -q listening "$OUT"; then
    printf '%-66s %s\n' "$label" "HARNESS: listener did not start"; kill $spid 2>/dev/null; return
  fi
  out=$(ip netns exec "$cns" "$PY" "$TCP" connect "$dip" 9100 "$@" 2>&1)
  kill $spid 2>/dev/null; wait $spid 2>/dev/null
  printf '%-66s %s\n' "$label" "$out"
}
echo "== one 169.254/16 on both of mid's cables, and a wired network"
try "M1  big -> mid's big-facing address, bound to big's wired one" big mid $MID1 --src "$(wired big)"
try "M2  big -> mid's big-facing address, plain connect" big mid $MID1
try "M3  mid -> big's wired address, bound to mid's big-facing one" mid big "$(wired big)" --src $MID1
try "M4  mid -> big's wired address, plain connect" mid big "$(wired big)"
try "M5  big -> mid's wired address, bound to big's cable one" big mid "$(wired mid)" --src $BIG
try "M6  mid -> big's cable address, bound to mid's wired one" mid big $BIG --src "$(wired mid)"
try "M7  lap -> mid's lap-facing address, bound to lap's wired one" lap mid $MID0 --src "$(wired lap)"
try "M8  lap -> mid's lap-facing address, plain connect" lap mid $MID0
try "M9  big -> lap's cable address, bound to big's wired one" big lap $LAP --src "$(wired big)"
try "M10 big -> lap's wired address, plain connect" big lap "$(wired lap)"
rm -f "$OUT"
