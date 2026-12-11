"""Cam Mozaik Atölyesi: bir resmi vitray ya da kare mozaik desenine çevirir.

Çalıştırmak için VS Code terminalinde:
    streamlit run cam_mozaik.py
"""
import io

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy import ndimage
from scipy.cluster.vq import kmeans2, vq
from skimage.color import lab2rgb, rgb2lab
from skimage.measure import label
from skimage.morphology import disk
from skimage.segmentation import find_boundaries, slic

AKISKAN, KIVRIMLI, DUZ, KARE = "Akışkan (şekli takip eder)", "Kıvrımlı", "Düz kesim", "Kare mozaik"

UZUN_KENAR = 1200  # işlem boyutu (piksel)
CIZGI_RENKLERI = {
    "Kurşun (koyu)": (30, 30, 34),
    "Derz (gri)": (150, 146, 138),
    "Derz (beyaz)": (235, 232, 224),
}


def resmi_hazirla(veri: bytes) -> np.ndarray:
    resim = ImageOps.exif_transpose(Image.open(io.BytesIO(veri))).convert("RGBA")
    zemin = Image.new("RGBA", resim.size, "white")  # saydam alanlar beyaz olsun
    resim = Image.alpha_composite(zemin, resim).convert("RGB")
    oran = UZUN_KENAR / max(resim.size)
    boyut = (max(1, round(resim.width * oran)), max(1, round(resim.height * oran)))
    return np.array(resim.resize(boyut, Image.LANCZOS))


def vitray_parcalari(rgb, adet, duzen):
    """Resimdeki kenarları izleyen, düzensiz cam parçaları."""
    return slic(rgb, n_segments=adet, compactness=duzen, sigma=1.5,
                start_label=1, channel_axis=-1)


def bosluklari_doldur(harita):
    """0 olan pikselleri en yakın parçaya katar."""
    _, (yy, xx) = ndimage.distance_transform_edt(harita == 0, return_indices=True)
    return harita[yy, xx]


def zayif_sinirlari_birlestir(sekil, lab, d=4, esik=8):
    """Yumuşak renk geçişleri (ör. gökyüzü) kesim sınırı sayılmasın."""
    n = sekil.max() + 1
    ciftler, farklar = [], []
    for eksen in (0, 1):
        a = np.moveaxis(sekil, eksen, 0)
        c = np.moveaxis(lab, eksen, 0)
        i, j = np.nonzero(a[:-1] != a[1:])
        fark = c[np.maximum(i - d, 0), j] - c[np.minimum(i + 1 + d, len(c) - 1), j]
        x, y = a[i, j], a[i + 1, j]
        ciftler.append(np.minimum(x, y) * n + np.maximum(x, y))
        farklar.append(np.linalg.norm(fark, axis=1))
    cift, ters = np.unique(np.concatenate(ciftler), return_inverse=True)
    ort = np.bincount(ters, np.concatenate(farklar)) / np.maximum(np.bincount(ters), 1)
    kok = np.arange(n)

    def bul(x):
        while kok[x] != x:
            kok[x] = kok[kok[x]]
            x = kok[x]
        return x

    for c in cift[ort < esik]:
        kok[bul(c % n)] = bul(c // n)
    return np.array([bul(x) for x in range(n)])[sekil]


def ana_sekiller(rgb, renk_sayisi, adet):
    """Resimdeki ana şekiller. Kesimler bu şekillerin sınırını aşmaz."""
    h, w = rgb.shape[:2]
    resim = Image.fromarray(rgb)
    # Tüy, yaprak damarı gibi dokular elensin diye küçük kopyada bakılır
    kucuk_resim = resim.resize((max(1, w // 3), max(1, h // 3)), Image.LANCZOS)
    lab = rgb2lab(np.array(kucuk_resim.filter(ImageFilter.MedianFilter(5))))
    duz = lab.reshape(-1, 3)
    ornek = duz[::5]
    k = min(renk_sayisi, 10, len(np.unique(ornek.round(1), axis=0)))
    if k < 2:
        return np.ones((h, w), dtype=int)
    merkez, _ = kmeans2(ornek, k, minit="++", iter=30, seed=3)
    kod, _ = vq(duz, merkez)
    kod = kod.reshape(lab.shape[:2])
    olasilik = [np.asarray(Image.fromarray((kod == i).astype(np.uint8) * 255)
                           .filter(ImageFilter.GaussianBlur(1.2))
                           .resize((w, h), Image.BICUBIC)) for i in range(k)]
    sekil = label(np.argmax(olasilik, axis=0) + 1, connectivity=1, background=0)
    yumusak = rgb2lab(np.array(resim.filter(ImageFilter.GaussianBlur(1.5))))
    sekil = zayif_sinirlari_birlestir(sekil, yumusak)
    kucuk = np.bincount(sekil.ravel()) < h * w / adet / 3
    sekil[kucuk[sekil]] = 0
    if not sekil.any():
        return np.ones((h, w), dtype=int)
    return label(bosluklari_doldur(sekil), connectivity=1, background=0)


def dalga(boyut, adim, rng):
    """Yumuşak, rastgele dalgalanma (standart sapması 1)."""
    h, w = boyut
    kaba = rng.standard_normal((int(h / adim) + 4, int(w / adim) + 4))
    ince = ndimage.zoom(kaba, (h / kaba.shape[0], w / kaba.shape[1]), order=3)
    ince = np.pad(ince, ((0, 2), (0, 2)), mode="edge")[:h, :w]
    return ince / ince.std()


def akiskan_parcalar(sekil, adet, kivrim):
    """Nesnelerin çevresini dolanan kavisli şeritler, sonra enine kesim."""
    en = max(6.0, (sekil.size / adet / 1.5) ** 0.5)  # şerit genişliği
    boy = 1.25 * en                                  # tohum aralığı
    sinir = find_boundaries(sekil, mode="thick")
    if not sinir.any():  # tek renk resim: çerçeveyi izle
        sinir[[0, -1], :] = True
        sinir[:, [0, -1]] = True
    uzaklik = ndimage.distance_transform_edt(~sinir)
    rng = np.random.default_rng(5)
    uzaklik += dalga(sekil.shape, 3 * en, rng) * kivrim / 100 * 0.35 * en
    uzaklik = np.maximum(uzaklik, 0)
    sira = (uzaklik / en).astype(int)
    serit = label(sekil * (sira.max() + 1) + sira, connectivity=1, background=0)

    sonuc = np.zeros_like(serit)
    sayac = 0
    for i, dilim in enumerate(ndimage.find_objects(serit)):
        maske = serit[dilim] == i + 1
        u = np.where(maske, uzaklik[dilim], -1)
        alt = sira[dilim][maske][0] * en  # bu şeridin iç sınırı
        orta = alt + min(0.5 * en, 0.7 * (u.max() - alt))
        aday = np.argwhere(maske & (np.abs(u - orta) <= 1))
        if len(aday) == 0:
            aday = np.argwhere(u == u.max())
        tohum = np.zeros(maske.shape, dtype=int)
        while len(aday):  # orta çizgi boyunca aralıklı tohumlar
            y, x = aday[0]
            sayac += 1
            tohum[y, x] = sayac
            aday = aday[np.hypot(aday[:, 0] - y, aday[:, 1] - x) >= boy]
        sonuc[dilim][maske] = bosluklari_doldur(tohum)[maske]
    return label(sonuc, connectivity=1, background=0)


def kivrimli_parcalar(sekil, adet, kivrim):
    """Dalgalı kesim çizgileriyle serbest parçalar."""
    h, w = sekil.shape
    boy = max(6.0, (h * w / adet) ** 0.5)
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[boy / 2:h:boy, boy / 2:w:boy]
    yy = np.clip(yy + rng.uniform(-0.3, 0.3, yy.shape) * boy, 0, h - 1).astype(int)
    xx = np.clip(xx + rng.uniform(-0.3, 0.3, xx.shape) * boy, 0, w - 1).astype(int)
    tohum = np.zeros((h, w), dtype=int)
    tohum[yy.ravel(), xx.ravel()] = np.arange(1, yy.size + 1)
    hucre = bosluklari_doldur(tohum)
    genlik = kivrim / 100 * 0.4 * boy
    y, x = np.indices((h, w))
    konum = [y + genlik * dalga((h, w), 1.1 * boy, rng),
             x + genlik * dalga((h, w), 1.1 * boy, rng)]
    bukulmus = ndimage.map_coordinates(hucre, konum, order=0, mode="reflect")
    return label(sekil * (bukulmus.max() + 1) + bukulmus, connectivity=1, background=0)


def kare_parcalar(yukseklik, genislik, adet):
    """Elde dizilmiş gibi, satırları hafif kaydırılmış kare taşlar."""
    kenar = max(4, round((yukseklik * genislik / adet) ** 0.5))
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:yukseklik, 0:genislik]
    satir = yy // kenar
    kaydirma = rng.integers(0, kenar, satir.max() + 1)
    sutun = (xx + kaydirma[satir]) // kenar
    kimlik = satir * (sutun.max() + 1) + sutun
    _, etiket = np.unique(kimlik, return_inverse=True)
    return etiket.reshape(yukseklik, genislik) + 1


def incelikleri_temizle(etiket, adet, yuvarlak):
    """Elle kesilemeyecek ince şeritleri ve kırıntıları komşu parçaya katar."""
    r = int(np.clip((etiket.size / adet) ** 0.5 / 8, 1, 4))
    sekil = disk(r) if yuvarlak else np.ones((2 * r + 1, 2 * r + 1))

    govde = np.zeros_like(etiket)
    for i, dilim in enumerate(ndimage.find_objects(etiket)):
        if dilim is None:
            continue
        maske = np.pad(etiket[dilim] == i + 1, r + 1)
        kalan = ndimage.binary_opening(maske, structure=sekil)[r + 1:-r - 1, r + 1:-r - 1]
        govde[dilim][kalan] = i + 1
    if not govde.any():
        return etiket

    parcalar = label(bosluklari_doldur(govde), connectivity=1, background=0)
    kirinti = np.bincount(parcalar.ravel()) < max((2 * r + 1) ** 2, etiket.size / adet / 6)
    parcalar[kirinti[parcalar]] = 0
    return label(bosluklari_doldur(parcalar), connectivity=1, background=0)


def renkleri_sec(rgb, etiket, renk_sayisi):
    """Her parçaya, sınırlı sayıdaki cam renginden birini verir."""
    lab = rgb2lab(rgb)
    sira = np.arange(1, etiket.max() + 1)
    ort = np.stack([ndimage.mean(lab[..., k], etiket, sira) for k in range(3)], axis=1)

    benzersiz = np.unique(ort.round(1), axis=0)
    if len(benzersiz) <= renk_sayisi:
        merkez = benzersiz
    else:
        merkez, _ = kmeans2(ort, renk_sayisi, minit="++", iter=40, seed=3)
    renk_no, _ = vq(ort, merkez)

    kullanilan, renk_no = np.unique(renk_no, return_inverse=True)
    merkez = merkez[kullanilan]
    koyudan_aciga = np.argsort(merkez[:, 0])
    yeni_no = np.argsort(koyudan_aciga)
    merkez = merkez[koyudan_aciga]
    palet = (lab2rgb(merkez[None])[0] * 255).round().astype(np.uint8)
    return palet, yeni_no[renk_no]


def onizleme(etiket, palet, renk_no, kalinlik, cizgi_rengi, parlak):
    boya = palet[renk_no][etiket - 1].astype(np.float32)
    sinir = find_boundaries(etiket, mode="thick")
    if kalinlik > 1:
        sinir = ndimage.binary_dilation(sinir, iterations=kalinlik - 1)

    if parlak:
        rng = np.random.default_rng(11)
        adet = etiket.max()
        sira = np.arange(1, adet + 1)
        yy, xx = np.indices(etiket.shape)
        capraz = yy + xx
        en_az = ndimage.minimum(capraz, etiket, sira)[etiket - 1]
        en_cok = ndimage.maximum(capraz, etiket, sira)[etiket - 1]
        gecis = (capraz - en_az) / np.maximum(en_cok - en_az, 1)
        ton = rng.normal(1.0, 0.05, adet)[etiket - 1]  # her cam biraz farklı
        kenara_uzaklik = ndimage.distance_transform_edt(~sinir)
        pah = 0.78 + 0.22 * np.clip(kenara_uzaklik / 7, 0, 1)  # kenar gölgesi
        boya *= (ton * pah * (1.16 - 0.26 * gecis))[..., None]
        damar = ndimage.gaussian_filter(rng.standard_normal(etiket.shape), 2.5)
        boya += (damar / damar.std() * 6)[..., None]

    boya = np.clip(boya, 0, 255).astype(np.uint8)
    boya[sinir] = cizgi_rengi
    cerceve = max(6, kalinlik * 4)
    resim = Image.fromarray(boya)
    return ImageOps.expand(resim, border=cerceve, fill=cizgi_rengi)


def kalip_ciz(etiket, renk_no, olcek=2):
    """Siyah çizgili, her parçanın renk numarası yazılı kesim kalıbı."""
    buyuk = np.repeat(np.repeat(etiket, olcek, axis=0), olcek, axis=1)
    sinir = find_boundaries(buyuk, mode="thick")
    sinir[[0, 1, -2, -1], :] = True
    sinir[:, [0, 1, -2, -1]] = True
    resim = Image.fromarray(np.where(sinir, 0, 255).astype(np.uint8))
    kalem = ImageDraw.Draw(resim)

    for i, dilim in enumerate(ndimage.find_objects(etiket)):
        maske = np.pad(etiket[dilim] == i + 1, 1)
        uzaklik = ndimage.distance_transform_edt(maske)
        y, x = np.unravel_index(uzaklik.argmax(), uzaklik.shape)
        yaricap = uzaklik[y, x]
        boyut = int(np.clip(yaricap * 0.9, 6, 14)) * olcek
        konum = ((x - 1 + dilim[1].start + 0.5) * olcek,
                 (y - 1 + dilim[0].start + 0.5) * olcek)
        kalem.text(konum, str(renk_no[i] + 1), fill=0, anchor="mm",
                   font=ImageFont.load_default(size=boyut))
    return resim.point(lambda p: 255 if p > 128 else 0)


def renk_tablosu(etiket, palet, renk_no, genislik_cm):
    cm_piksel = genislik_cm / etiket.shape[1]
    alanlar = np.bincount(etiket.ravel())[1:]
    satirlar = []
    for i, renk in enumerate(palet):
        secili = renk_no == i
        satirlar.append({
            "no": i + 1,
            "kod": "#{:02X}{:02X}{:02X}".format(*renk),
            "adet": int(secili.sum()),
            "alan": float(alanlar[secili].sum()) * cm_piksel ** 2,
        })
    return satirlar


def pdf_yap(kalip, genislik_cm):
    """Tek sayfa, gerçek ölçüde kesim kalıbı."""
    tampon = io.BytesIO()
    kalip.convert("RGB").save(tampon, format="PDF", quality=95,
                              resolution=kalip.width / (genislik_cm / 2.54))
    return tampon.getvalue()


def liste_pdf_yap(tablo):
    """A4 boyutunda renk listesi (cam alışverişi için)."""
    sayfa = Image.new("RGB", (1240, 1754), "white")  # 150 dpi A4
    kalem = ImageDraw.Draw(sayfa)
    cevir = str.maketrans({})
    for ad in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            yazi = ImageFont.truetype(ad, 28)
            break
        except OSError:
            continue
    else:  # Türkçe harfli yazı tipi bulunamazsa harfleri sadeleştir
        yazi = ImageFont.load_default(size=28)
        cevir = str.maketrans("ıİşŞğĞçÇöÖüÜ²", "iIsSgGcCoOuU2")
    kalem.text((100, 90), "Renk listesi (fire payı hariç)".translate(cevir),
               fill="black", font=yazi)
    for i, s in enumerate(tablo):
        y = 160 + 47 * i
        kalem.rectangle([100, y, 190, y + 34], fill=s["kod"], outline="black")
        metin = f"{s['no']}.   {s['kod']}   {s['adet']} parça   {s['alan']:.0f} cm²"
        kalem.text((220, y + 2), metin.translate(cevir), fill="black", font=yazi)
    tampon = io.BytesIO()
    sayfa.save(tampon, format="PDF", resolution=150)
    return tampon.getvalue()


def png_yap(resim):
    tampon = io.BytesIO()
    resim.save(tampon, format="PNG")
    return tampon.getvalue()


@st.cache_data(show_spinner="Camlar kesiliyor...", max_entries=5)
def isle(veri, stil, adet, renk_sayisi, duzen, kivrim, kalinlik, cizgi_adi, parlak, genislik_cm):
    rgb = resmi_hazirla(veri)
    if stil == AKISKAN:
        etiket = akiskan_parcalar(ana_sekiller(rgb, renk_sayisi, adet), adet, kivrim)
    elif stil == KIVRIMLI:
        etiket = kivrimli_parcalar(ana_sekiller(rgb, renk_sayisi, adet), adet, kivrim)
    elif stil == DUZ:
        etiket = vitray_parcalari(rgb, adet, duzen)
    else:
        etiket = kare_parcalar(*rgb.shape[:2], adet)
    etiket = incelikleri_temizle(etiket, adet, yuvarlak=stil != KARE)
    palet, renk_no = renkleri_sec(rgb, etiket, renk_sayisi)
    mozaik = onizleme(etiket, palet, renk_no, kalinlik, CIZGI_RENKLERI[cizgi_adi], parlak)
    kalip = kalip_ciz(etiket, renk_no)
    tablo = renk_tablosu(etiket, palet, renk_no, genislik_cm)
    yukseklik_cm = genislik_cm * rgb.shape[0] / rgb.shape[1]
    return (rgb, png_yap(mozaik), png_yap(kalip), pdf_yap(kalip, genislik_cm),
            liste_pdf_yap(tablo), tablo, int(etiket.max()), yukseklik_cm)


def main():
    st.set_page_config(page_title="Cam Mozaik Atölyesi", page_icon="🪟", layout="wide")
    st.title("Cam Mozaik Atölyesi")

    with st.sidebar:
        st.header("Ayarlar")
        stil = st.radio("Kesim türü", [AKISKAN, KIVRIMLI, DUZ, KARE])
        adet = st.slider("Yaklaşık parça sayısı", 50, 2000, 400, 50)
        renk_sayisi = st.slider("En fazla cam rengi", 3, 32, 14)
        duzen, kivrim = 15, 50
        if stil in (AKISKAN, KIVRIMLI):
            kivrim = st.slider("Kıvrım miktarı", 0, 100, 50,
                               help="Yüksek değer daha dalgalı, ama kesmesi daha zor.")
        if stil == DUZ:
            duzen = st.slider("Parça düzeni", 5, 40, 15,
                              help="Düşük: resmin kenarlarını izler. Yüksek: daha düzgün parçalar.")
        kalinlik = st.slider("Çizgi kalınlığı", 1, 5, 2)
        cizgi_adi = st.selectbox("Çizgi rengi", list(CIZGI_RENKLERI))
        parlak = st.checkbox("Cam parlaklığı", True)
        genislik_cm = st.number_input("Eserin gerçek genişliği (cm)", 10, 300, 60)

    dosya = st.file_uploader("Bir resim yükle", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if dosya is None:
        st.info("Sade, ana konusu belli ve renkleri canlı resimler en iyi sonucu verir.")
        return

    try:
        rgb, mozaik, kalip, pdf, liste_pdf, tablo, parca, yukseklik_cm = isle(
            dosya.getvalue(), stil, adet, renk_sayisi, duzen, kivrim,
            kalinlik, cizgi_adi, parlak, genislik_cm)
    except (OSError, Image.DecompressionBombError):
        st.error("Bu dosya açılamadı. Başka bir resim dene.")
        return

    ortalama = (genislik_cm * yukseklik_cm / parca) ** 0.5
    st.write(f"**{parca} parça · {len(tablo)} renk · {genislik_cm} × {yukseklik_cm:.0f} cm** "
             f"· ortalama parça yaklaşık {ortalama:.1f} cm")
    if ortalama < 1.5:
        st.warning("Parçalar elle kesmek için çok küçük. Parça sayısını azalt ya da eseri büyüt.")

    sekme1, sekme2, sekme3 = st.tabs(["Önizleme", "Kesim kalıbı", "Renk listesi"])
    with sekme1:
        sol, sag = st.columns(2)
        sol.image(rgb, caption="Asıl resim")
        sag.image(mozaik, caption="Cam mozaik")
        st.download_button("Mozaiği indir (PNG)", mozaik, "mozaik.png", "image/png")
    with sekme2:
        st.image(kalip, caption="Numaralar renk listesine karşılık gelir.")
        st.download_button("Gerçek ölçülü kalıbı indir (PDF)", pdf, "kalip.pdf",
                           "application/pdf")
    with sekme3:
        for s in tablo:
            st.markdown(
                f"<span style='display:inline-block;width:42px;height:18px;background:{s['kod']};"
                f"border:1px solid #333;vertical-align:middle'></span>&nbsp; "
                f"<b>{s['no']}</b> · {s['kod']} · {s['adet']} parça · {s['alan']:.0f} cm²",
                unsafe_allow_html=True)
        st.download_button("Renk listesini indir (PDF)", liste_pdf, "renk_listesi.pdf",
                           "application/pdf")
        st.caption("Cam alırken kesim firesi için yaklaşık %25-30 fazlasını hesapla.")


if __name__ == "__main__":
    main()
