"""Safe local NPZ header/raw payload inventory, no pickle/model execution."""
import ast,hashlib,json,struct,zipfile
from pathlib import Path
def inspect(path):
    p=Path(path); items={}
    with zipfile.ZipFile(p) as z:
        for name in z.namelist():
            raw=z.read(name)
            if raw[:6]!=b"\x93NUMPY": raise ValueError("not NPY")
            major=raw[6]; n=2 if major==1 else 4
            size=int.from_bytes(raw[8:8+n],"little")
            header=ast.literal_eval(raw[8+n:8+n+size].decode("latin1").strip())
            if "O" in header["descr"]:raise ValueError("object dtype forbidden")
            items[name]={"header":header,"payload_sha256":hashlib.sha256(raw[8+n+size:]).hexdigest(),"bytes":len(raw)}
    return {"path":str(p.resolve()),"file_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size,"arrays":items,"qualification":"head diagnostic output/deltas, NOT a checkpoint"}
if __name__=="__main__":
    import sys
    print(json.dumps([inspect(x) for x in sys.argv[1:]],indent=2))
