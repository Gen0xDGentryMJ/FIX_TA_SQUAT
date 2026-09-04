#!/usr/bin/env python3
import json
import re
from pathlib import Path

nb_path = Path(r'c:\Users\L\Playtest_finals\FIX_TA_SQUAT\Data_Pipeline_Dataset_Private_116.ipynb')
nb = json.loads(nb_path.read_text(encoding='utf-8'))

updated = 0

for cell_idx, cell in enumerate(nb.get('cells', [])):
    src_list = cell.get('source', [])
    
    if isinstance(src_list, list):
        src = ''.join(src_list)
    else:
        src = src_list
    
    if 'simpan_grafik_dan_data' not in src:
        continue
    
    lines = src.split('\n')
    new_lines = []
    
    for line in lines:
        if 'def simpan_grafik_dan_data' in line or line.strip().startswith('#'):
            new_lines.append(line)
            continue
        
        if 'simpan_grafik_dan_data(' in line:
            call_match = re.search(r'simpan_grafik_dan_data\(([^)]+)\)', line)
            if call_match:
                args_str = call_match.group(1)
                
                # Count commas at top level (outside strings and parens)
                arg_count = 1
                in_string = False
                string_char = None
                paren_depth = 0
                
                for char in args_str:
                    if char in ('"', "'") and (not in_string or string_char == char):
                        in_string = not in_string
                        string_char = char if in_string else None
                    elif char == '(' and not in_string:
                        paren_depth += 1
                    elif char == ')' and not in_string:
                        paren_depth -= 1
                    elif char == ',' and not in_string and paren_depth == 0:
                        arg_count += 1
                
                # Jika hanya 2 argumen, tambahkan PIPELINE_TAG
                if arg_count == 2:
                    new_line = line.replace(
                        call_match.group(0),
                        call_match.group(0)[:-1] + ', PIPELINE_TAG)'
                    )
                    new_lines.append(new_line)
                    updated += 1
                    print(f"[Cell {cell_idx}] FIXED:")
                    print(f"  FROM: {line.strip()}")
                    print(f"  TO:   {new_line.strip()}")
                else:
                    new_lines.append(line)
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)
    
    cell['source'] = '\n'.join(new_lines).splitlines(keepends=True)

nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
print(f"\n✅ Total calls updated: {updated}")
