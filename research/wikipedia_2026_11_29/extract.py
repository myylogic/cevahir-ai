# Article text and first sentences from a (partial) cirrussearch content dump. Run with python -I.
# Input: a gzip file that may be cut short. Output (in the output folder): text.txt (one article a line, its plain
# text), firsts.tsv (the article's line number <TAB> its title <TAB> the first sentence of its opening text),
# counts.json.
import gzip, json, re, sys, os, zlib
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
SENT = re.compile(r"(?<=[.!?])\s+")
n_art = n_chars = 0
with open(src, "rb") as raw, open(os.path.join(out, "text.txt"), "w", encoding="utf-8") as ft, \
        open(os.path.join(out, "firsts.tsv"), "w", encoding="utf-8") as ff:
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    rest = b""
    while True:
        chunk = raw.read(1 << 20)
        if not chunk:
            break
        try:
            data = d.decompress(chunk)
        except zlib.error:
            break
        lines = (rest + data).split(b"\n")
        rest = lines.pop()
        for line in lines:
            if not line.startswith(b'{"') or line.startswith(b'{"index"'):
                continue
            try:
                doc = json.loads(line)
            except ValueError:
                continue
            if doc.get("namespace") != 0:
                continue
            title, text = (doc.get("title") or "").strip(), (doc.get("text") or "").strip()
            opening = (doc.get("opening_text") or "").strip()
            if not title or len(text) < 200:
                continue
            ft.write(text.replace("\n", " ") + "\n")
            line_no = n_art
            n_art += 1
            n_chars += len(text) + 1
            if opening:
                first = SENT.split(opening.replace("\n", " "), 1)[0]
                if 20 <= len(first) <= 300:
                    ff.write("%d\t%s\t%s\n" % (line_no, title.replace("\t", " "), first))
json.dump({"articles": n_art, "characters": n_chars}, open(os.path.join(out, "counts.json"), "w"))
print(n_art, "articles,", n_chars, "characters")
