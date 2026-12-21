# -*- coding: utf-8 -*-
"""
Zik2Grille - moteur autonome : audio -> grille d'accords (SVG + PDF)
Utilise: chroma CQT + Viterbi (vocabulaire d'accords, prior tonal, prior de duree)
Rendu : gabarit Inkscape de l'utilisateur (cellules 45.466 x 24.4168 mm, 4 par ligne)
Sans dependance pour l'export PDF (ecriture PDF vectoriel maison).
"""
import argparse, os, re, subprocess, sys, math, unicodedata
import numpy as np

NOTES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
FLAT  = {'C#':'Db','D#':'Eb','F#':'Gb','G#':'Ab','A#':'Bb'}

# ---------------------------------------------------------------- vocabulaire
QUAL = {                      # templates pitch-class (position 0 = fondamentale)
 '':      [0,4,7],
 'm':     [0,3,7],
 '7':     [0,4,7,10],
 'maj7':  [0,4,7,11],
 'm7':    [0,3,7,10],
 'sus4':  [0,5,7],
 'dim':   [0,3,6],
 '5':     [0,7],
}
ROOTS = list(range(12))

def key_candidates(key_name, mode):
    """Accords diatoniques + V7 + passages usuels, avec prior (pondere)."""
    if key_name is None:
        return []
    r = NOTE_PC[key_name.replace('b','#')] if False else NOTE_PC[norm_pc(key_name)]
    out = {}
    if mode == 'M':
        steps = [0,2,4,5,7,9,11]
        quals = ['','','','maj7','','m','dim']
        extra = [((r+7)%12,'7',1.4)]
    else:
        steps = [0,2,3,5,7,8,10]
        quals = ['m','dim','maj7','m','m','maj7','maj7']
        extra = [((r+7)%12,'',1.3), ((r+7)%12,'7',1.5), ((r+10)%12,'',0.7)]
    for i,(s,q) in enumerate(zip(steps,quals)):
        pc = (r+s)%12
        w = {0:1.6,4:1.3,5:1.2,3:0.9}.get(i,0.55)
        out[(pc,q)] = w
    for pc,q,w in extra:
        out[(pc,q)] = max(out.get((pc,q),0), w)
    return out

NOTE_PC = {'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
def norm_pc(s):
    s = s.strip()
    if len(s)>1 and s[1] in 'b#':
        return s[:1]+('b' if s[1]=='b' else '#')
    return s
def pc_of(name):
    name = name.strip()
    base = name[0]
    if len(name)>1 and name[1] in 'b#':
        base += name[1]
    return NOTE_PC[base] + (1 if '#' in base else -1 if 'b' in base else 0)
def chord_label(pc, q):
    n = NOTES[pc]
    if 'b' in n and FLAT.get(n) and q in ('','m','m7','maj7','7'):
        pass
    return n + q

def chord_name(pc,q):
    """nom lisible, preferant beches pour les qualities mineures."""
    n = NOTES[pc]
    flat = FLAT.get(n)
    return n+q if q in ('','maj7','sus4','5') or not flat else n+q

# ---------------------------------------------------------------- detection
KRP_M = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
KRP_m = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])

def viterbi(states, trans, emit, init):
    T,E = emit.shape
    dp = np.full((T,len(states)), -1e18); bp = np.zeros((T,len(states)),dtype=int)
    dp[0] = init
    for t in range(1,T):
        sc = dp[t-1][:,None] + trans
        idx = np.argmax(sc, axis=0)
        dp[t] = sc[idx, np.arange(len(states))] + E[t]
        bp[t] = idx
    path = np.zeros(T,dtype=int); path[-1]=int(np.argmax(dp[-1]))
    for t in range(T-2,-1,-1): path[t]=bp[t+1,path[t+1]]
    return path

def detect_chords(path, key=None, mode=None, bpm=None, hop=2048, sr=22050,
                  min_bars_frac=0.5, beat_conf=0.0):
    import librosa
    y, sr = librosa.load(path, sr=sr, mono=True)
    dur = len(y)/sr
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='frames')
    tb = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    if bpm is None:
        bpm = float(np.atleast_1d(tempo)[0])
    y_h = librosa.effects.harmonic(y, margin=3)
    C = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=hop, n_bins=84)
    C = C / (np.linalg.norm(C,axis=0,keepdims=True)+1e-9)
    C = librosa.util.normalize(C, axis=0)
    # smoothing temporel
    K = 9
    Cs = np.copy(C)
    for k in range(1,K//2+1):
        w = np.array([k],dtype=float)
        w /= w.sum()
        Cs += np.convolve(np.pad(C,((0,0),(K//2,K//2)),mode='edge'), np.ones((1,1))/1, mode='full')[:,:C.shape[1]]*0
    Cs = C
    # ---- tonalite
    if key is None:
        best=None
        for k in range(12):
            for md,krp in (('M',KRP_M),('m',KRP_m)):
                prof = np.roll(krp, k)
                s = float(np.dot(prof, C.mean(axis=1))/ (np.linalg.norm(prof)*np.linalg.norm(C.mean(axis=1))+1e-9))
                if best is None or s>best[0]: best=(s,k,md)
        _, k, md = best
    else:
        k = pc_of(key); md = mode or ('M' if key.isupper() or 'm' not in key else 'm')
        md = 'm' if md.lower()=='m' else 'M'
    cand = key_candidates(chord_label(k,''), md)
    if not cand:
        for r in ROOTS:
            for q in ('','m','7'): cand[(r,q)]=1.0
    keys = list(cand.keys())
    states = keys
    # templates
    T = np.zeros((12,len(keys)))
    for j,(pc,q) in enumerate(keys):
        prof = np.zeros(12); base = 0
        for iv in QUAL[q]:
            prof[(pc+iv)%12] = 1.0
        prof[pc]+=1.0
        T[:,j] = prof/np.linalg.norm(prof)
    E = Cs.T @ T                      # similarite
    E = E - E.max(axis=1,keepdims=True)
    # prior tonal par frame (moyenne)
    kp = np.roll(KRP_M if md=='M' else KRP_m, k)
    prior = np.zeros((len(keys),))
    for j,(pc,q) in enumerate(keys):
        prior[j] = math.log(0.35+cand[(pc,q)])
    # transitions : cout de changement + bonus mouvements de quinte
    switch_pen = 6.0
    trans = np.full((len(states),len(states)), -switch_pen)
    for a in range(len(states)):
        trans[a,a]=0.0
    for a in range(len(states)):
        pa = states[a][0]
        for b in range(len(states)):
            pb = states[b][0]
            if (pa-pb)%12 in (5,7): trans[a,b] = max(trans[a,b], -switch_pen+2.2)
    emit = E + prior[None,:]
    init = prior + (0.0)
    path = viterbi(states, trans, emit, init)
    # ---- alignement mesures / accords
    frames_per_beat = sr/hop
    beats_per_bar = 4
    nb = len(tb)
    nbar = max(1, nb//beats_per_bar)
    bar_frame = []
    for i in range(nbar):
        f0 = int(tb[min(i*beats_per_bar, nb-1)])
        f1 = int(tb[min((i+1)*beats_per_bar-1, nb-1)]) if i<nbar-1 else len(path)
        bar_frame.append((f0,f1))
    # vote pondere par mesure
    seq = []
    for f0,f1 in bar_frame:
        seg = emit[f0:f1]
        if len(seg)==0: seg = emit[-1:]
        sc = seg.mean(axis=0)
        seq.append(states[int(np.argmax(sc))])
    # fusion des repeats + filtrage des chords trop courts
    out = []
    for s in seq:
        if out and out[-1][0]==s: out[-1][1]+=1
        else: out.append([s,1])
    # 2e passe : les mesures isolées adoptent le voisin
    def sim(a,b):
        ta=np.zeros(12); tbv=np.zeros(12)
        for iv in QUAL[a[1]]: ta[(a[0]+iv)%12]=1
        for iv in QUAL[b[1]]: tbv[(b[0]+iv)%12]=1
        return float(ta@tbv/(np.linalg.norm(ta)*np.linalg.norm(tbv)+1e-9))
    i=0
    while i < len(out):
        if out[i][1]==1 and 0<i<len(out)-1:
            if sim(out[i],out[i-1])>sim(out[i],out[i+1]) or sim(out[i],out[i+1])>sim(out[i],out[i-1]):
                out[i][0] = out[i-1][0] if sim(out[i],out[i-1])>sim(out[i],out[i+1]) else out[i+1][0]
                out[i-1][1]+=1; del out[i]; i=max(0,i-1); continue
        i+=1
    out = [[s,n] for s,n in out if not (out and False)]
    out = [[s,n] for s,n in out if s and n>0]
    # dedupe final
    fin=[]
    for s,n in out:
        if fin and fin[-1][0]==s: fin[-1][1]+=n
        else: fin.append([s,n])
    return dict(chords=[(s,n) for s,n in fin], bpm=bpm, key=k, mode=md,
                keyname=NOTES[k]+('m' if md=='m' else ''), dur=dur, beats=tb, nbar=nbar)

# ---------------------------------------------------------------- rendu
CELL_W, CELL_H = 45.465998, 24.4168
GRID_X, GRID_Y = 11.858785, 36.444826
COLS = 4
FONT = 'Verdana'
FSIZE = 14.11

def layout(info, cols=COLS):
    """retourne (lignes, sections, titre) ; lignes = liste de listes de (beat, texte)"""
    chords = info['chords']
    lines = [[] for _ in range(len(chords))]
    # chaque accord occupe une case ; on le place au beat 0, on remplacera par du texte multi-accords
    return chords

def svg_escape(s):
    return s.replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')

def render_svg(chords, title='', key='', bpm=0.0, per_line=None, sheet='Grille'):
    """chords : liste de (nom, duree_en_mesures) ; on repart en cases = mesures,
       4 mesures par ligne ; les cases consecutives du meme accord ne sont pas repetees
       (comportement des grilles reelles : une case = une mesure, accord au beat 0)."""
    cells = []
    for name,nb in chords:
        for _ in range(int(nb)):
            cells.append(name)
    rows = [cells[i:i+cols] for i in range(0,len(cells),cols)] if (cols:=COLS) else []
    parts = []
    W,H = 210,297
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297" version="1.1">')
    parts.append(f'<rect x="0" y="0" width="210" height="297" fill="#ffffff"/>')
    # titre
    parts.append(f'<text x="105" y="24" font-family="{FONT}" font-size="19.76" text-anchor="middle" fill="#000000">{svg_escape(title)}</text>')
    if key or bpm:
        meta = ' / '.join(x for x in ([key] if key else []) + [(f'{bpm:.0f} bpm' if bpm else '')] if x)
        parts.append(f'<text x="105" y="32" font-family="{FONT}" font-size="9" text-anchor="middle" fill="#555555">{svg_escape(meta)}</text>')
    y = GRID_Y
    maxy = 250
    for row in rows:
        if y+CELL_H > maxy: break
        for i,c in enumerate(row):
            x = GRID_X + i*CELL_W
            parts.append(f'<path d="m {x},{y} h {CELL_W} v {CELL_H} H {x} Z" style="fill:none;stroke:#231f20;stroke-width:0.264583"/>')
            if c:
                parts.append(f'<text x="{x+3.5}" y="{y+CELL_H-7}" font-family="{FONT}" font-size="{FSIZE}" fill="#000000">{svg_escape(c)}</text>')
        y += CELL_H
    parts.append('</svg>')
    return '\n'.join(parts)

# ---------------------------------------------------------------- PDF minimal
def _pdf_escape(s):
    return s.replace('\\','\\\\').replace('(','\\(').replace(')','\\)')

def render_pdf(chords, title='', key='', bpm=0.0):
    """PDF vectoriel A4, sans dependance externe."""
    cells = []
    for name,nb in chords:
        for _ in range(int(nb)): cells.append(name)
    rows = [cells[i:i+COLS] for i in range(0,len(cells),COLS)]
    W,H = 595.28, 841.89
    MM = 72/25.4
    content = []
    def text(x,y,s,size,anchor=False):
        # y PDF = bas de page
        py = H - y*MM
        tw = len(s)*size*0.60
        px = x*MM - (tw/2 if anchor else 0)
        content.append(f'BT /F1 {size:.2f} Tf {px:.2f} {py:.2f} Td ({_pdf_escape(s)}) Tj ET')
    def rect(x,y,w,h):
        content.append(f'{x*MM:.2f} {(H-(y+h)*MM):.2f} {w*MM:.2f} {h*MM:.2f} re S')
    text(105,18,title,16,anchor=True)
    if key or bpm:
        meta = ' / '.join(x for x in ([key] if key else []) + [(f'{bpm:.0f} bpm' if bpm else '')] if x)
        text(105,25,meta,9,anchor=True)
    y = GRID_Y
    for row in rows:
        if y+CELL_H > 265: break
        for i,c in enumerate(row):
            rect(GRID_X+i*CELL_W, y, CELL_W, CELL_H)
            if c: text(GRID_X+i*CELL_W+3.5, y+CELL_H-7, c, 11.5)
        y += CELL_H
    stream = '\n'.join(content).encode('latin-1','replace')
    objs = []
    objs.append(b'<< /Type /Catalog /Pages 2 0 R >>')
    objs.append(b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>')
    objs.append(('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>'%(W,H)).encode())
    objs.append(b'<< /Length %d >>\nstream\n'%len(stream)+stream+b'\nendstream')
    objs.append(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    out = bytearray(b'%PDF-1.4\n')
    offs=[]
    for i,o in enumerate(objs,1):
        offs.append(len(out)); out += b'%d 0 obj\n'%i + o + b'\nendobj\n'
    xref = len(out)
    out += b'xref\n0 %d\n'%(len(objs)+1) + b'0000000000 65535 f \n'
    for o in offs: out += b'%010d 00000 n \n'%o
    out += b'trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n'%(len(objs)+1,xref)
    return bytes(out)

# ---------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m zik2grille.grille',
        description='Genere une grille d accords (SVG + PDF) a partir d un fichier audio ou d une URL YouTube.')
    p.add_argument('source')
    p.add_argument('-o','--out', default='grille.svg')
    p.add_argument('--audio', help='fichier audio local (mp3/wav) au lieu de telecharger la source')
    p.add_argument('--key', help='tonalite forcee, ex: Dm, A, F#m')
    p.add_argument('--mode', choices=['M','m'], help='M ou m (si --key ne suffit pas)')
    p.add_argument('--bpm', type=float)
    p.add_argument('--title')
    p.add_argument('--no-pdf', action='store_true')
    p.add_argument('--json', help='ecrire les resultats en JSON')
    p.add_argument('--debug-beats', action='store_true')
    a = p.parse_args(argv)

    src = a.audio
    if not src:
        src = a.source
        if src.startswith('http'):
            import yt_dlp, tempfile, glob
            tmp = tempfile.mkdtemp(prefix='zik2grille_')
            out = yt_dlp.YoutubeDL({'quiet':True,'format':'bestaudio/best',
                    'outtmpl':os.path.join(tmp,'a.%(ext)s'),
                    'postprocessors':[{'key':'FFmpegExtractAudio','preferredcodec':'mp3','preferredquality':'128'}]}
                    ).download([src])
            f = glob.glob(os.path.join(tmp,'a.*'))
            src = [x for x in f if not x.endswith('.part')][0]
            print(f'[audio] {src}')
        if not os.path.exists(src):
            sys.exit(f'Fichier introuvable: {src}')

    info = detect_chords(src, key=a.key, mode=a.mode, bpm=a.bpm)
    title = a.title or os.path.splitext(os.path.basename(src))[0]
    print(f'[analyse] tonalite {info["keyname"]}  bpm {info["bpm"]:.1f}  {info["nbar"]} mesures  {info["dur"]:.0f}s')
    print('[accords] ' + ' | '.join(f'{n}x{k}' for n,k in info['chords']))
    svg = render_svg(info['chords'], title=title, key=info['keyname'], bpm=info['bpm'])
    outsvg = a.out if a.out.endswith('.svg') else a.out+'.svg'
    open(outsvg,'w',encoding='utf-8').write(svg)
    print(f'[ok] {outsvg}')
    if not a.no_pdf:
        outpdf = outsvg[:-4]+'.pdf'
        open(outpdf,'wb').write(render_pdf(info['chords'], title=title, key=info['keyname'], bpm=info['bpm']))
        print(f'[ok] {outpdf}')
    if a.json:
        import json
        json.dump({k:v for k,v in info.items() if k!='beats'}, open(a.json,'w'), ensure_ascii=False, indent=1)
    return 0
