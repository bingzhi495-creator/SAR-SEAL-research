import os
from model import *
cairobin=TMP/'cairo/Library/bin'
if cairobin.exists():
    os.environ['PATH']=str(cairobin)+os.pathsep+os.environ['PATH']
    dll=os.add_dll_directory(str(cairobin))
import cairosvg
