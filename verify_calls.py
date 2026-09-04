#!/usr/bin/env python3
import json
import re
from pathlib import Path

nb = json.loads(Path(r'c:\Users\L\Playtest_finals\FIX_TA_SQUAT\Data_Pipeline_Dataset_Private_116.ipynb').read_text(encoding='utf-8'))

calls_2arg = []
calls_3arg = []
calls_other = []

for idx, cell in enumerate(nb['cells']):
    src = ''.join(cell.get('source', []))
    if 'simpan_grafik_dan_data(' not in src or 'def simpan' in src:
        continue
    
    lines = src.split('\n')
    for line_num, line in enumerate(lines):
        if 'simpan_grafik_dan_data(' not in line or 'def' in line:
            continue
        
        call_match = re.search(r'simpan_grafik_dan_data\(([^)]+)\)', line)
        if not call_match:
            continue
        
        args_str = call_match.group(1)
        
        # Count top-level commas
        arg_count = 1
        in_str = False
        str_char = None
        paren_d = 0
        
        for c in args_str:
            if c in ('"', "'") and (not in_str or str_char == c):
                in_str = not in_str
                str_char = c if in_str else None
            elif c == '(' and not in_str:
                paren_d += 1
            elif c == ')' and not in_str:
                paren_d -= 1
            elif c == ',' and not in_str and paren_d == 0:
                arg_count += 1
        
        info = (idx, line_num, line.strip())
        if arg_count == 2:
            calls_2arg.append(info)
        elif arg_count == 3:
            calls_3arg.append(info)
        else:
            calls_other.append((info, arg_count))

print(f'✅ Calls dengan 2 args (perlu FIX): {len(calls_2arg)}')
for cell, ln, line in calls_2arg[:5]:
    print(f'  [{cell}:{ln}] {line[:100]}')

print(f'\n✅ Calls dengan 3 args (BAIK): {len(calls_3arg)}')
for cell, ln, line in calls_3arg[:5]:
    print(f'  [{cell}:{ln}] {line[:100]}')

print(f'\n⚠️ Calls dengan arg count lain: {len(calls_other)}')
for (cell, ln, line), cnt in calls_other[:5]:
    print(f'  [{cell}:{ln}] args={cnt} | {line[:100]}')
