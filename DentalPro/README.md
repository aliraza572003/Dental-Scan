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
& "$HOME\.local\bin\uv.exe" run --offline --python 3.12 --with ultralytics --with dill server.py
```

## Structure
| File | Kaam |
|---|---|
| `run.bat` | `uv` install (agar na ho) aur app start |
| `server.py` | Local server: image grayscale, model detection, result JSON |
| `index.html` | Screen: upload, zoom, magnifier, brightness, findings, review, PDF |
| `best.pt`, `dental9.pt`, `dental3.pt`, `align.pt` | Findings models (neeche **Models** dekho) |
| `yolo26s-seg-teeth.pt` | Daant ke numbers (FDI) aur outline |
| `enhance_xray.m` | MATLAB se sirf dikhane wali image saaf karna (optional) |
| `history/` | Har analysis isi PC par save (git mein nahi jata) |

```
index.html  --X-ray-->  server.py  -->  5 models
index.html  <--boxes--  server.py  <--  har finding ka sab se acha model
```

## Features
- Upload ke baad sirf **X-ray** dikhta hai; neeche right **Analyze** dabao
- Analyze ke baad left bar: **X-ray**, **All Frames**, har mili hui finding ka apna frame (ginti ke saath), **Tooth Segmentation**
- Har finding ke neeche ek line ki explanation (tooltip aur PDF mein bhi)
- **History**: har analysis save hoti hai; Open / PDF Report / Delete
- Ek se zyada X-rays upload, **Prev / Next**
- Zoom, drag, magnifier, brightness, contrast, markers show/hide
- **Needs attention** (Cavity, Broken, Missing, Wisdom) aur **earlier treatment** (Root canal, Crown) alag
- Ek daant ki findings ek saath (`Cavity + Crown`)
- Ghalat finding untick karo, phir **PDF Report → Save as PDF**
- **Follow-up Review**: 2 se 4 X-rays side by side

`%` model ka confidence hai, bimari ka size ya barhna nahi.

## Models
Bari model files GitHub par nahi hain (100 MB limit); alag se DentalPro folder mein rakho. Jo file na ho, app use skip kar deti hai.

| File | Kahan se | Findings |
|---|---|---|
| `best.pt` | is repo mein ([MOPG-7 dataset](https://data.mendeley.com/datasets/24wytrvtcz/1)) | Missing tooth, Root canal, Broken tooth |
| `dental9.pt` | [EuricoGVP/YOLO26_Dental_Detection](https://huggingface.co/EuricoGVP/YOLO26_Dental_Detection) | Cavity, Wisdom, Crown, Filling, Implant, Bridge |
| `dental3.pt` | [zengzic/dental-panoramic-detector](https://huggingface.co/zengzic/dental-panoramic-detector) | Impacted tooth |
| `align.pt` | owner se (Kaggle 31-class dataset par trained) | Infection, Broken root, Bone loss, Malaligned, Fracture |
| `yolo26s-seg-teeth.pt` | is repo mein | Tooth numbering |

Har finding ka model aur cut-off `server.py` ke `SOURCE` mein hai. Cut-offs oonche rakhe hain (precision pehle): kam lekin zyada sahi findings.
Missing tooth tab dikhta hai jab numbering mein daant ka gap ho **aur** kisi model ne wahan missing dekha ho.

## Limitations
- Findings miss ho sakti hain aur ghalat bhi aa sakti hain
- Bone loss, alignment aur fracture `align.pt` se aate hain, jo kamzor hai; aksar nahi dikhenge
- Infection aur cavity ki pakad abhi average hai
- Wisdom tooth ka matlab impacted nahi
- Panoramic X-ray ke liye hai

## Masail
| Masla | Hal |
|---|---|
| `program not found: server.py` | `server.py` wale folder mein jao |
| Port 8000 busy | Purani app wala terminal band karo |
| Screen purani dikhe | `Ctrl+F5` |
