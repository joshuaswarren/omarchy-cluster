#!/bin/bash
# Three machines in a row on two cables, the middle one with both cables in one link-local network, rebuilt with
# veth pairs in private network namespaces. Needs no root and touches nothing outside its own namespaces:
#
#   unshare -Urnm bash chain.sh
#
# Namespaces: big (one cable), mid (two cables, both 169.254/16, route metrics 101 and 102), lap (one cable).
# mid's tb0 faces lap and has the lower metric; mid's tb1 faces big. Each line is one TCP connection: OK with the
# two addresses it ran between, or FAIL with the error.
set -u
PY=${PY:-python3}
H=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d)
# /run belongs to the real root; cover it with a tmpfs that exists only in this private mount namespace.
mount -t tmpfs tmpfs /run && mkdir -p /run/netns || { echo "cannot make network namespaces here"; exit 9; }
for n in big mid lap; do ip netns add $n || exit 9; ip -n $n link set lo up; done
ip link add tb0 netns mid type veth peer name tb0 netns lap
ip link add tb1 netns mid type veth peer name tb0 netns big
MID0=169.254.200.1; MID1=169.254.25.1; BIG=169.254.2.5; LAP=169.254.30.1
ip -n mid addr add $MID0/16 dev tb0 noprefixroute; ip -n mid link set tb0 up
ip -n mid addr add $MID1/16 dev tb1 noprefixroute; ip -n mid link set tb1 up
ip -n mid route add 169.254.0.0/16 dev tb0 metric 101 src $MID0
ip -n mid route add 169.254.0.0/16 dev tb1 metric 102 src $MID1
ip -n big addr add $BIG/16 dev tb0; ip -n big link set tb0 up
ip -n lap addr add $LAP/16 dev tb0; ip -n lap link set tb0 up
# reverse-path filtering as read on the middle machine: 1 for "all", 2 (loose) on both cable interfaces
for n in big mid lap; do
  ip netns exec $n sysctl -q -w net.ipv4.conf.all.rp_filter=1 net.ipv4.conf.default.rp_filter=2
done
ip netns exec mid sysctl -q -w net.ipv4.conf.tb0.rp_filter=2 net.ipv4.conf.tb1.rp_filter=2
# ARP_IGNORE=1: mid answers ARP for an address only on the interface that holds it, as another lane read on the
# middle machine (all, and both cable interfaces). The default, 0, answers on any interface.
A=${ARP_IGNORE:-0}
ip netns exec mid sysctl -q -w net.ipv4.conf.all.arp_ignore=$A net.ipv4.conf.tb0.arp_ignore=$A \
  net.ipv4.conf.tb1.arp_ignore=$A
echo "mid arp_ignore $A"
sleep 1
echo "kernel $(uname -r)"
echo "== mid routes"; ip -n mid route show
try() {  # try <label> <client ns> <server ns> <server listen ip[%dev]> <dest ip> [client args...]
  label=$1; cns=$2; sns=$3; lip=$4; dip=$5; shift 5
  : > "$T/srv.out"
  ip netns exec $sns $PY -u "$H/tcp.py" serve $lip 9100 > "$T/srv.out" 2>&1 &
  spid=$!
  for _ in $(seq 100); do grep -q listening "$T/srv.out" && break; sleep 0.1; done
  if ! grep -q listening "$T/srv.out"; then
    printf '%-62s %s\n' "$label" "HARNESS: listener did not start"; kill $spid 2>/dev/null; return
  fi
  out=$(ip netns exec $cns $PY "$H/tcp.py" connect $dip 9100 "$@" 2>&1)
  kill $spid 2>/dev/null; wait $spid 2>/dev/null
  printf '%-62s %s\n' "$label" "$out"
}
echo "== as addressed (one 169.254/16 on both of mid's cables)"
try "T1  mid -> big, plain connect"                         mid big 0.0.0.0 $BIG
echo "   mid's neighbour entries for big after T1: $(ip -n mid neigh show $BIG | tr '\n' ';')"
try "T2  mid -> big, source bound to mid's big-facing address" mid big 0.0.0.0 $BIG --src $MID1
try "T3  big -> mid's big-facing address"                   big mid 0.0.0.0 $MID1
try "T4  mid -> lap, plain connect"                         mid lap 0.0.0.0 $LAP
try "T5  lap -> mid's lap-facing address"                   lap mid 0.0.0.0 $MID0
try "T6  mid -> lap, source bound to mid's BIG-facing address" mid lap 0.0.0.0 $LAP --src $MID1
try "T7  mid -> big, socket bound to device tb1"            mid big 0.0.0.0 $BIG --src $MID1 --dev tb1
try "T8  big -> mid, mid's listener bound to device tb1"    big mid "0.0.0.0%tb1" $MID1
try "T9  lap -> mid's BIG-facing address"                   lap mid 0.0.0.0 $MID1
try "T10 big -> lap"                                        big lap 0.0.0.0 $LAP
try "T11 lap -> big"                                        lap big 0.0.0.0 $BIG
echo "== A: a source rule on mid for its big-facing address (addresses unchanged)"
ip -n mid rule add from $MID1 lookup 102
ip -n mid route add 169.254.0.0/16 dev tb1 src $MID1 table 102
try "A1  mid -> big, plain connect"                         mid big 0.0.0.0 $BIG
try "A2  mid -> big, source bound to mid's big-facing address" mid big 0.0.0.0 $BIG --src $MID1
try "A3  big -> mid's big-facing address"                   big mid 0.0.0.0 $MID1
try "A4  mid -> lap, plain connect"                         mid lap 0.0.0.0 $LAP
try "A5  lap -> mid's lap-facing address"                   lap mid 0.0.0.0 $MID0
ip -n mid rule del from $MID1 lookup 102; ip -n mid route flush table 102
echo "== B: the big cable on a network of its own (10.78.0.0/30), no link-local address on it"
ip -n mid addr del $MID1/16 dev tb1; ip -n mid route del 169.254.0.0/16 dev tb1 2>/dev/null
ip -n big addr del $BIG/16 dev tb0
ip -n mid addr add 10.78.0.1/30 dev tb1; ip -n big addr add 10.78.0.2/30 dev tb0
try "B1  mid -> big, plain connect"                         mid big 0.0.0.0 10.78.0.2
try "B2  big -> mid, plain connect"                         big mid 0.0.0.0 10.78.0.1
try "B3  mid -> big, source bound"                          mid big 0.0.0.0 10.78.0.2 --src 10.78.0.1
try "B4  mid -> lap, plain connect"                         mid lap 0.0.0.0 $LAP
try "B5  lap -> mid's lap-facing address"                   lap mid 0.0.0.0 $MID0
rm -rf "$T"
