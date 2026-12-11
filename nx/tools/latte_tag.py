#!/usr/bin/env python3
"""G172 (B1 + A2): the Latte translator tag of the S2-T cache, computed exactly as cmake/SwitchPort.cmake does
(CAFE_LATTE_TAG: SHA-256 of "<path>\n<contents without CR>" over CAFE_LATTE_TAG_SOURCES, first 16 hex digits), so
cafe-shader build writes a shadercache.bin the console accepts. The file list is read from SwitchPort.cmake itself.

usage: latte_tag.py [repo root]  -> prints the tag
"""
import hashlib, os, re, sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
cmake = open(os.path.join(root, "cmake", "SwitchPort.cmake"), encoding="utf-8").read()
m = re.search(r"set\(CAFE_LATTE_TAG_SOURCES\s+(.*?)\)", cmake, re.S)
files = m.group(1).split()
text = b""
for f in files:
    data = open(os.path.join(root, f), "rb").read().replace(b"\r", b"")
    text += f.encode() + b"\n" + data
print(hashlib.sha256(text).hexdigest()[:16])
