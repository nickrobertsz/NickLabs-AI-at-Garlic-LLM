"""E3 console beacons and DNS-SD on IPv4 trusted LANs."""
import asyncio
import ipaddress
import json
import re
import socket

from dnslib import DNSRecord, DNSError, QTYPE

from . import core

RFC1918 = tuple(map(ipaddress.ip_network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
SERVICE = '_nicklabs._tcp.local.'
MDNS = ('224.0.0.251', 5353)
BEACON = ('239.255.41.34', 41434)


def lan(host):
    try:
        ip = ipaddress.IPv4Address(host)
    except ValueError:
        return False
    return any(ip in net for net in RFC1918)


def valid_worker(worker):
    if not isinstance(worker, dict):
        return False
    for key in ('arena_mib', 'free_arena_mib', 'free_disk_bytes'):
        if type(worker.get(key)) is not int or not 0 <= worker[key] < 2**63:
            return False
    def digest(s):
        return isinstance(s, str) and re.fullmatch('[0-9a-f]{64}', s)
    hashes, active = worker.get('cached_partitions'), worker.get('active_sha256')
    peers = worker.get('peer_rtt_ms', {})
    return (worker['free_arena_mib'] <= worker['arena_mib'] and
            (active == '' or digest(active)) and isinstance(hashes, list) and all(map(digest, hashes))
            and isinstance(peers, dict) and all(core.ID_RE.fullmatch(cid) and type(ms) in (int, float)
                                               and 0 <= ms <= 60000 for cid, ms in peers.items()))


def beacon(data, host):
    if not lan(host) or len(data) > 16384:
        return None
    try:
        msg = json.loads(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(msg, dict) or msg.get('app') != 'nicklabs-native' or msg.get('ip') != host:
        return None
    cid = msg.get('console_id')
    if not isinstance(cid, str):
        return None
    cid = cid.lower().replace(':', '-')
    if not core.ID_RE.fullmatch(cid):
        return None
    for key, minimum in (('api_port', 1), ('stage_port', 1 if msg.get('role') == 'stage' else 0)):
        port = msg.get(key, 0)
        if type(port) is not int or not minimum <= port <= 65535:
            return None
    if 'ftp_port' in msg and (type(msg['ftp_port']) != int or not 1 <= msg['ftp_port'] <= 65535):
        return None
    for key in ('gpu_arena_mib', 'ctx_limit'):
        if type(msg.get(key)) != int or msg[key] < 0:
            return None
    if msg.get('role') not in ('single', 'stage') or not isinstance(msg.get('models'), list):
        return None
    worker = msg.get('worker')
    if worker is not None:
        if isinstance(worker, dict) and 'cache_list_sha256' in worker:
            sha = worker['cache_list_sha256']
            if not isinstance(sha, str) or not re.fullmatch('[0-9a-f]{64}', sha) or 'cached_partitions' in worker:
                return None
            worker = {**worker, 'cached_partitions': []}
        if not valid_worker(worker):
            return None
    tags = []
    for m in msg['models']:
        tag = {'name': m, 'model': m} if isinstance(m, str) else m
        if not isinstance(tag, dict) or not isinstance(tag.get('name'), str) or not tag['name']:
            return None
        tags.append(tag)
    return {**msg, 'console_id': cid, 'models': tags}


def question(name, kind):
    q = DNSRecord.question(name, kind)
    q.header.id = q.header.rd = 0
    return q.pack()


class Listener(asyncio.DatagramProtocol):
    def __init__(self, discovery, mdns):
        self.discovery, self.mdns = discovery, mdns
        self.transport = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        host = addr[0]
        if not lan(host) or not self.discovery.settings.values['auto_discovery']:
            return
        if not self.mdns:
            msg = beacon(data, host)
            if msg:
                self.discovery.announce(host, msg)
            return
        try:
            pkt = DNSRecord.parse(data)
        except (DNSError, ValueError, RecursionError):
            return
        if not pkt.header.qr:
            return
        records = [r for r in pkt.rr + pkt.ar if r.ttl]
        endpoints = set()
        for rr in records:
            name = str(rr.rname).lower()
            if rr.rtype == QTYPE.SRV and name.endswith('.' + SERVICE) and rr.rdata.port:
                endpoints.add(name)
                # Probe the datagram source, never a target or address supplied by the packet.
                self.discovery.service(host, rr.rdata.port)
        for rr in records:
            if rr.rtype == QTYPE.PTR and str(rr.rname).lower() == SERVICE:
                instance = str(rr.rdata.label).lower()
                if instance.endswith('.' + SERVICE) and instance not in endpoints:
                    self.transport.sendto(question(instance, 'SRV'), MDNS)


async def listen(discovery, mdns):
    group, port = MDNS if mdns else BEACON
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('', port))
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                        socket.inet_aton(group) + socket.inet_aton('0.0.0.0'))
        sock.setblocking(False)
        transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(lambda: Listener(discovery, mdns), sock=sock)
        return transport
    except BaseException:
        sock.close()
        raise
