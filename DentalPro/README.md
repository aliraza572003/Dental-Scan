# Dental X-Ray Analysis

Panoramic (OPG) X-ray pe findings mark karne wala **support tool**. YOLO model Python mein chalta hai, screen browser mein khulti hai.

> Ye diagnosis nahi karta. Har finding dentist confirm kare.

## Naye Windows PC pe chalana
1. Code download karo: GitHub pe **Code → Download ZIP** (phir Extract All) ya `git clone <repo-link>`.
2. `run.bat` pe double-click karo. Windows roke to **More info → Run anyway**.
3. Browser mein `http://127.0.0.1:8000` khulega. Band karne ke liye terminal mein `Ctrl+C`.

Pehli dafa **internet** chahiye (`uv`, Python 3.12 aur libraries download hoti hain). **GPU zaroori nahi.**

Ek dafa chalne ke baad bina internet:

```powershell
& "$HOME\.local\bin\uv.exe" run --offline --python 3.12 --with ultralytics server.py
```

## Structure
| File | Kaam |
|---|---|
| `run.bat` | `uv` install (agar na ho) aur app start |
| `server.py` | Local server: image grayscale, model detection, result JSON |
| `index.html` | Screen: upload, zoom, magnifier, brightness, findings, review, PDF |
| `best.pt` | Trained YOLO model |

```
index.html  --X-ray-->  server.py  -->  best.pt
index.html  <--boxes--  server.py  <--  best.pt
```

## Features
- Ek se zyada X-rays upload, **Prev / Next**
- Zoom, drag, magnifier, brightness, contrast, markers show/hide
- **Needs attention** (Cavity, Broken, Missing, Wisdom) aur **earlier treatment** (Root canal, Crown) alag
- Ek daant ki findings ek saath (`Cavity + Crown`)
- Ghalat finding untick karo, phir **PDF Report → Save as PDF**
- **Follow-up Review**: History se patient ka purana X-ray chuno (left), naya X-ray upload karo (right). App batati hai kya **resolve** hua, kya **abhi bhi** hai, kya **naya** hai, aur nayi treatment. Zoom/drag dono pe ek saath, comparison PDF
- **Save**: analysis khud History mein nahi jati. **💾 Save** dabao → patient name (sirf letters aur spaces), contact (11 digits, jaise 03001234567, optional), condition (Normal / Needs attention / Critical), note → tab History mein save. Har patient ko khud ID milti hai (P-0001, P-0002...); follow-up aur same naam + number wale X-ray usi ID mein. Delete ke baad number dobara nahi milta Unsaved analysis `history/_unsaved` mein ek din rehti hai
- **Patients folder**: Save karte hi X-ray `Patients\<ID>\<date> <file>\X-ray.png` mein (jaise `Patients\P-0001\`). PDF sirf **PDF Report** / **Comparison PDF** button se. History mein **📂 Folder** se khulta hai; Delete se folder bhi hat jata hai
- **Unsaved X-ray**: naya upload, History se Open ya Follow-up se pehle app poochti hai: Save / Discard / Cancel
- **Missing teeth**: Tooth Segmentation aur overview mein 32-daant chart, aur jo daant detect nahi hue un ke FDI numbers (wisdom alag)

`%` model ka confidence hai, bimari ka size ya barhna nahi.

## Model
- Dataset: [Multi-clinic dental panoramic radiograph dataset](https://data.mendeley.com/datasets/24wytrvtcz/1)
- Saved validation score: mAP50 0.73, precision 69%, recall 73%

## Limitations
- Findings miss ho sakti hain aur ghalat bhi aa sakti hain
- Tooth numbering, gap, alignment, bone loss, impacted aur infection detect nahi hote
- Wisdom tooth ka matlab impacted nahi
- Panoramic X-ray ke liye hai

## Masail
| Masla | Hal |
|---|---|
| `program not found: server.py` | `server.py` wale folder mein jao |
| Port 8000 busy | Purani app wala terminal band karo |
| Screen purani dikhe | `Ctrl+F5` |
