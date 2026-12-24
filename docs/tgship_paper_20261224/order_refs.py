"""Order numeric references by first citation. Run with Python 3 in the manuscript folder."""
from pathlib import Path
import re
p=Path(__file__).resolve().parent
def read(name):
    return (p/(name+'.tex')).read_text(encoding='utf8')
refs={}
for name in ['core_refs','external_refs']:
    for line in read(name).splitlines():
        if not line.strip():continue
        key=re.match(r'\\bibitem\{([^}]+)\}',line).group(1)
        assert key not in refs
        refs[key]=line
body='\n'.join(read(x) for x in re.findall(r'\\input\{([^}]+)\}',read('main')) if x!='references')
ordered=list(dict.fromkeys(k for m in re.findall(r'\\cite\{([^}]+)\}',body) for k in m.split(',')))
assert set(ordered)==set(refs),(set(ordered)-set(refs),set(refs)-set(ordered))
(p/'references.tex').write_bytes(('\n'.join(refs[k] for k in ordered)+'\n').encode('utf8'))
print('references',len(ordered))
