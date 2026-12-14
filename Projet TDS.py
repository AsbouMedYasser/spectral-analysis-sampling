"""
Analyse spectrale et échantillonnage (TD-02 - DSP / TNS)
========================================================
Script pédagogique pour illustrer l'échantillonnage d'un signal analogique,
l'apparition du repliement spectral (aliasing), la reconstruction par filtre
passe-bas idéal (LPFi) et la validation numérique par FFT.

Fonctionnalités principales :
  1. Calcul analytique des spectres (signal original, signal échantillonné
     bilatéral/unilatéral, et signal filtré après LPFi).
  2. Diagnostic automatique du critère de Nyquist-Shannon (f_max < fs / 2)
     et affichage des équations temporelles x(t) et y(t).
  3. Mise en valeur visuelle des raies modifiées ou repliées (en rouge).
  4. Comparaison temporelle : signal continu x(t), échantillons x[n] et
     signal reconstruit y(t).
  5. Vérification numérique par FFT superposée aux raies théoriques.
  6. Récapitulatif global en console à la fin de l'exécution.
"""

import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ==============================================================================
# 1. MOTEUR D'ANALYSE SPECTRALE EXACTE (SOMME DE COSINUS + COMPOSANTE DC)
# ==============================================================================

def spectre_bilateral_original(dc=0.0, composantes=None):
    """
    Calcule le spectre bilatéral exact (en amplitude complexe) d'un signal
    analogique défini comme une somme de cosinus et d'une composante continue :

        x(t) = dc + somme_i [ A_i * cos(2 * pi * f_i * t + phi_i) ]

    Rappel théorique :
      A * cos(2*pi*f*t + phi) = (A/2)*exp(+j*phi)*exp(+j*2*pi*f*t)
                              + (A/2)*exp(-j*phi)*exp(-j*2*pi*f*t)
    Chaque cosinus de fréquence f > 0 produit donc deux raies symétriques
    en +f et -f d'amplitude complexe (A/2)*exp(±j*phi).

    Paramètres :
        dc          : amplitude de la composante continue (fréquence f = 0 Hz)
        composantes : liste de tuples (A, f) ou (A, f, phi_rad), avec :
                        - A       : amplitude crête du cosinus
                        - f       : fréquence en Hz
                        - phi_rad : phase initiale en radians (0.0 par défaut)

    Retourne :
        dict {frequence_Hz: amplitude_complexe} (les raies nulles sont filtrées)
    """
    spectre = defaultdict(complex)

    # La composante continue (DC) se situe uniquement à f = 0 Hz
    if dc != 0:
        spectre[0.0] += dc

    for comp in (composantes or []):
        A, f = comp[0], comp[1]
        phi = comp[2] if len(comp) == 3 else 0.0

        if f == 0:
            # Un terme à f = 0 avec phase phi vaut A*cos(phi) en continu
            spectre[0.0] += A * np.cos(phi)
        else:
            # Arrondi à 1e-6 Hz pour éviter les écarts flottants lors des sommes
            spectre[round(f, 6)] += (A / 2.0) * np.exp(1j * phi)
            spectre[round(-f, 6)] += (A / 2.0) * np.exp(-1j * phi)

    # Élimine les résidus numériques négligeables (< 1e-12)
    return {f: a for f, a in spectre.items() if abs(a) > 1e-12}


def spectre_bilateral_echantillonne(spectre_orig, fs, f_max):
    """
    Calcule le spectre bilatéral normalisé du signal échantillonné sur
    l'intervalle [-f_max, +f_max] par périodisation de période fs :

        X_s(f) = somme_{k = -inf}^{+inf} X(f - k * fs)

    Lorsqu'une réplique spectrale tombe sur une fréquence déjà occupée
    (cas d'aliasing / repliement), les amplitudes complexes s'additionnent.

    Paramètres :
        spectre_orig : dict {f_Hz: amp_complexe} du signal analogique original
        fs           : fréquence d'échantillonnage en Hz
        f_max        : borne supérieure (en valeur absolue) de la fenêtre tracée

    Retourne :
        dict {frequence_Hz: amplitude_complexe} sur [-f_max, +f_max]
    """
    spectre_ech = defaultdict(complex)

    # Détermine l'indice maximal k nécessaire pour couvrir [-f_max, +f_max]
    f_sig_max = max((abs(f) for f in spectre_orig), default=0.0)
    k_max = int(np.ceil((f_max + f_sig_max) / fs)) + 1

    # Duplique chaque raie originale à toutes les positions f_orig + k * fs
    for k in range(-k_max, k_max + 1):
        for f_orig, amp in spectre_orig.items():
            f_rep = round(f_orig + k * fs, 6)
            if -f_max <= f_rep <= f_max:
                spectre_ech[f_rep] += amp

    return {f: a for f, a in spectre_ech.items() if abs(a) > 1e-12}


def convertir_en_unilateral(spectre_bilateral):
    """
    Convertit un spectre bilatéral (valide pour un signal réel) en spectre
    unilatéral (f >= 0) représentant l'amplitude physique de chaque cosinus :
      - Pour f = 0 Hz : l'amplitude reste |X(0)| (pas de fréquence négative associée).
      - Pour f > 0 Hz : les raies en +f et -f sont regroupées -> 2 * |X(f)|.

    Paramètres :
        spectre_bilateral : dict {f_Hz: amp_complexe}

    Retourne :
        dict {f_Hz: amplitude_reelle_positive} pour f >= 0
    """
    unilateral = {}
    for f, amp in spectre_bilateral.items():
        if f == 0:
            unilateral[0.0] = abs(amp)
        elif f > 0:
            unilateral[f] = 2.0 * abs(amp)
    return unilateral


def filtre_passe_bas_ideal(spectre_bilateral, fc, inclure_bord=True):
    """
    Simule un filtre passe-bas idéal (LPFi) de fréquence de coupure fc (Hz) :
    conserve uniquement les composantes telles que |f| <= fc (ou |f| < fc).

    Paramètres :
        spectre_bilateral : dict {f_Hz: amp_complexe}
        fc                : fréquence de coupure en Hz
        inclure_bord      : si True, garde la fréquence exacte |f| == fc

    Retourne :
        dict {f_Hz: amp_complexe} après filtrage
    """
    if inclure_bord:
        return {f: a for f, a in spectre_bilateral.items() if abs(f) <= fc}
    return {f: a for f, a in spectre_bilateral.items() if abs(f) < fc}


def frequence_repliee(f, fs):
    """
    Calcule la fréquence apparente (dans [0, fs/2]) d'une composante de
    fréquence f après échantillonnage à fs :

        f_alias = | f - round(f / fs) * fs |

    Exemple : avec fs = 8 kHz, une raie à 6 kHz se replie sur |6 - 8| = 2 kHz.
    """
    return abs(f - np.floor(f / fs + 0.5) * fs)


def detecter_aliasing(composantes, fs):
    """
    Vérifie chaque composante fréquentielle vis-à-vis du critère de
    Nyquist-Shannon (f < fs / 2) et affiche un diagnostic en console.
    """
    f_nyquist = fs / 2.0
    print(f"--- Diagnostic d'aliasing (fs = {fs:g} Hz, Nyquist = {f_nyquist:g} Hz) ---")
    aliasing_trouve = False

    for comp in composantes:
        f = comp[1]
        if f > f_nyquist:
            # Dépassement strict de la fréquence de Nyquist -> repliement garanti
            aliasing_trouve = True
            f_alias = frequence_repliee(f, fs)
            print(f"  [ALIASING]       f = {f:g} Hz (> {f_nyquist:g} Hz) -> se replie sur {f_alias:g} Hz")
        elif f == f_nyquist:
            # Cas limite : +fs/2 et -fs/2 coïncident exactement
            print(f"  [LIMITE NYQUIST] f = {f:g} Hz (= fs/2) -> chevauchement exact de +fs/2 et -fs/2")
        else:
            print(f"  [OK]             f = {f:g} Hz (< {f_nyquist:g} Hz)")

    if not aliasing_trouve:
        print("  Aucun repliement strict (f > fs/2) détecté.")


def expression_signal(spectre_bilateral):
    """
    Reconstruit et formate l'expression analytique temporelle :
        x(t) = A0 + somme_k A_k * cos(2*pi*f_k*t + phi_k)
    à partir d'un spectre bilatéral donné.
    """
    termes = []
    for f in sorted(spectre_bilateral):
        a = spectre_bilateral[f]
        if f == 0:
            if abs(a) > 1e-12:
                termes.append(f"{a.real:g}")
        elif f > 0:
            # Amplitude réelle = 2 * |X(f)| ; phase = angle(X(f))
            A = 2.0 * abs(a)
            phi = np.angle(a)
            ph_str = "" if abs(phi) < 1e-9 else f"{phi / np.pi:+.3g}π"
            termes.append(f"{A:g}·cos(2π·{f:g}·t{ph_str})")
    return " + ".join(termes) if termes else "0"


def spectres_identiques(spec_a, spec_b, tol=1e-9):
    """
    Compare deux spectres de raies (fréquences et amplitudes complexes) à une
    tolérance numérique près pour savoir si le signal est reconstruit sans perte.
    """
    if set(spec_a) != set(spec_b):
        return False
    return all(abs(spec_a[f] - spec_b[f]) < tol for f in spec_a)


def synthetiser_signal(spectre_bilateral, t):
    """
    Évalue numériquement le signal temporel réel sur le vecteur de temps t
    par synthèse de Fourier inverse :
        x(t) = Re( somme_f X(f) * exp(j * 2 * pi * f * t) )
    """
    y = np.zeros_like(t, dtype=complex)
    for f, amp in spectre_bilateral.items():
        y += amp * np.exp(2j * np.pi * f * t)
    return y.real


def afficher_table_spectre(spectre, titre, unilateral=False):
    """Affiche dans la console la liste triée des fréquences (en kHz) et amplitudes."""
    print(f"  {titre}")
    symbole = "A" if unilateral else "|X(f)|"
    for f in sorted(spectre):
        amp = abs(spectre[f])
        print(f"    f = {f / 1000:7.2f} kHz  |  {symbole} = {amp:g}")


# ==============================================================================
# 2. FONCTIONS DE TRACÉ (FRÉQUENTIEL & TEMPOREL)
# ==============================================================================

def tracer_spectre(ax, spectre, titre, f_min, f_max, couleur="tab:blue",
                   fc_filtre=None, spec_reference=None):
    """
    Trace un diagramme en bâtons (stem) des raies spectrales en fonction de la
    fréquence en kHz sur l'axe Matplotlib `ax`.

    Paramètres :
        ax             : objet Axes Matplotlib cible
        spectre        : dict {f_Hz: amp_complexe_ou_reelle} à tracer
        titre          : titre affiché au-dessus du graphique
        f_min, f_max   : bornes horizontales en Hz (converties en kHz pour l'affichage)
        couleur        : couleur principale des raies conformes
        fc_filtre      : si fourni (en Hz), surligne la bande passante [-fc, +fc] du LPFi
        spec_reference : si fourni, compare chaque raie à la référence ; toute raie
                         ajoutée ou modifiée par aliasing est tracée en rouge vif
    """
    freqs = sorted(spectre)
    amps = [abs(spectre[f]) for f in freqs]

    if freqs:
        if spec_reference is not None:
            # Classe les raies selon qu'elles correspondent exactement au signal original
            f_ok, a_ok, f_err, a_err = [], [], [], []
            for f in freqs:
                amp = abs(spectre[f])
                ref = spec_reference.get(f, 0.0)
                if abs(spectre[f] - ref) < 1e-9:
                    f_ok.append(f / 1000.0)
                    a_ok.append(amp)
                else:
                    f_err.append(f / 1000.0)
                    a_err.append(amp)

            if f_ok:
                ml, sl, _ = ax.stem(f_ok, a_ok, basefmt=" ", label="Raies fidèles")
                plt.setp(sl, color=couleur, linewidth=1.8)
                plt.setp(ml, color=couleur, markersize=5)
            if f_err:
                ml, sl, _ = ax.stem(f_err, a_err, basefmt=" ", label="Raies altérées / aliasing")
                plt.setp(sl, color="crimson", linewidth=2.2)
                plt.setp(ml, color="crimson", markersize=6)
        else:
            freqs_khz = [f / 1000.0 for f in freqs]
            ml, sl, _ = ax.stem(freqs_khz, amps, basefmt=" ")
            plt.setp(sl, color=couleur, linewidth=1.8)
            plt.setp(ml, color=couleur, markersize=5)

        # Étiquette numérique au-dessus de chaque raie
        y_offset = max(amps) * 0.04
        for f, a in zip(freqs, amps):
            ax.text(f / 1000.0, a + y_offset, f"{a:.3g}", ha="center", va="bottom", fontsize=8)

    # Zone ombrée représentant la bande passante du filtre passe-bas idéal (LPFi)
    if fc_filtre is not None:
        fc_khz = fc_filtre / 1000.0
        x_left = -fc_khz if f_min < 0 else 0
        ax.axvspan(x_left, fc_khz, color="tab:green", alpha=0.12, label=f"LPFi (fc = {fc_khz:g} kHz)")
        ax.axvline(fc_khz, color="tab:green", linestyle="--", linewidth=1.2)
        if f_min < 0:
            ax.axvline(-fc_khz, color="tab:green", linestyle="--", linewidth=1.2)

    if fc_filtre is not None or spec_reference is not None:
        ax.legend(loc="upper right", fontsize=8)

    ax.set_title(titre, fontsize=10, fontweight="bold")
    ax.set_xlabel("Fréquence (kHz)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(f_min / 1000.0, f_max / 1000.0)
    ax.set_ylim(0, (max(amps) * 1.32) if amps else 1.0)
    ax.grid(True, linestyle=":", alpha=0.7)


def tracer_comparaison_temporelle(ax, spec_orig, spec_rec, fs, composantes):
    """
    Trace dans le domaine temporel (en millisecondes) :
      - le signal continu original x(t),
      - les échantillons discrets x[n] prélevés à la fréquence fs,
      - le signal reconstruit y(t) après passage dans le LPFi (si fc est défini).
    """
    # Adapte la fenêtre d'observation à la plus basse fréquence du signal (~2.5 périodes)
    f_non_nulles = [c[1] for c in composantes if c[1] > 0]
    f_min_sig = min(f_non_nulles) if f_non_nulles else fs / 4.0
    duree = min(max(2.5 / f_min_sig, 8.0 / fs), 0.01)

    t_c = np.linspace(0, duree, 2000)                  # Grille temporelle fine pour les courbes continues
    t_s = np.arange(0, duree + 1e-12, 1.0 / fs)        # Instants d'échantillonnage n * Ts

    x_orig = synthetiser_signal(spec_orig, t_c)
    x_ech = synthetiser_signal(spec_orig, t_s)

    ax.plot(t_c * 1000, x_orig, color="tab:blue", linewidth=1.6, label="Analogique original x(t)")
    ax.plot(t_s * 1000, x_ech, "ko", markersize=4.5, label=f"Échantillons x[n] (fs = {fs/1000:g} kHz)")

    if spec_rec is not None:
        y_rec = synthetiser_signal(spec_rec, t_c)
        ok = spectres_identiques(spec_rec, spec_orig)
        couleur_rec = "tab:green" if ok else "crimson"
        etat = "y(t) = x(t)" if ok else "y(t) ≠ x(t) (aliasing)"
        ax.plot(t_c * 1000, y_rec, color=couleur_rec, linestyle="--", linewidth=1.8,
                label=f"Reconstruit LPFi : {etat}")

    ax.set_title("Comparaison dans le domaine temporel", fontsize=10, fontweight="bold")
    ax.set_xlabel("Temps (ms)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(loc="upper right", fontsize=8)


def analyser_exercice(nom, dc, composantes, fs, f_max, fc=None,
                      afficher_unilateral=True, afficher_temporel=True,
                      sauver_dossier=None):
    """
    Orchestre l'analyse complète d'un cas d'étude :
      1. Diagnostic d'aliasing dans la console.
      2. Calcul des spectres original, échantillonné et filtré (LPFi).
      3. Affichage des équations x(t) et y(t) et du verdict de reconstruction.
      4. Génération d'une planche multi-graphes (spectres + domaine temporel).

    Retourne :
        dict récapitulatif des résultats clés pour le résumé final en console.
    """
    print(f"\n==================== {nom} ====================")
    detecter_aliasing(composantes, fs)

    # Calculs spectraux théoriques
    spec_orig = spectre_bilateral_original(dc, composantes)
    spec_ech_bilat = spectre_bilateral_echantillonne(spec_orig, fs, f_max)
    spec_ech_unilat = convertir_en_unilateral(spec_ech_bilat)
    spec_rec = filtre_passe_bas_ideal(spec_ech_bilat, fc) if fc is not None else None

    eq_orig = expression_signal(spec_orig)
    eq_rec = expression_signal(spec_rec) if spec_rec is not None else None

    print(f"  Signal original    : x(t) = {eq_orig}")
    afficher_table_spectre(spec_orig, "Spectre bilatéral original :")

    # Détermine l'état d'aliasing et la qualité de reconstruction pour le résumé
    f_nyquist = fs / 2.0
    raies_repliees = [
        f"{c[1]/1000:g} kHz -> {frequence_repliee(c[1], fs)/1000:g} kHz"
        for c in composantes if c[1] > f_nyquist
    ]
    etat_aliasing = (
        f"Oui ({', '.join(raies_repliees)})"
        if raies_repliees else "Non (f <= fs/2)"
    )

    if spec_rec is not None:
        print(f"  Signal reconstruit : y(t) = {eq_rec}")
        ok = spectres_identiques(spec_rec, spec_orig)
        verdict = "PARFAITE : y(t) = x(t)" if ok else "ALTÉRÉE : y(t) ≠ x(t) (repliement spectral)"
        print(f"  => Reconstruction (LPFi fc = {fc/1000:g} kHz) : {verdict}")
        etat_reconstruct = "Parfaite (y = x)" if ok else "Altérée (y ≠ x)"
    else:
        etat_reconstruct = "Sans LPFi"

    # Construction dynamique de la figure selon les sous-graphes activés
    nb_lignes = 2 + int(afficher_unilateral) + int(afficher_temporel)
    fig = plt.figure(figsize=(12, 2.75 * nb_lignes), constrained_layout=True)
    gs = GridSpec(nb_lignes, 2, figure=fig)
    fig.suptitle(f"{nom}  (fs = {fs/1000:g} kHz)", fontsize=13, fontweight="bold")

    f_orig_lim = max([abs(f) for f in spec_orig] + [fc or 0.0, fs / 2.0]) * 1.25

    # Ligne 0 : spectre original seul ou côte à côte avec le spectre reconstruit
    if spec_rec is not None:
        ax_orig = fig.add_subplot(gs[0, 0])
        ax_rec = fig.add_subplot(gs[0, 1])
        tracer_spectre(ax_orig, spec_orig, "1. Spectre bilatéral original", -f_orig_lim, f_orig_lim, "tab:blue")
        tracer_spectre(
            ax_rec, spec_rec,
            f"2. Spectre reconstruit après LPFi (fc = {fc/1000:g} kHz)",
            -f_orig_lim, f_orig_lim, "tab:green",
            fc_filtre=fc, spec_reference=spec_orig,
        )
    else:
        ax_orig = fig.add_subplot(gs[0, :])
        tracer_spectre(ax_orig, spec_orig, "1. Spectre bilatéral original", -f_orig_lim, f_orig_lim, "tab:blue")

    ligne = 1
    num = 3 if spec_rec is not None else 2

    # Spectre unilatéral du signal échantillonné
    if afficher_unilateral:
        ax_uni = fig.add_subplot(gs[ligne, :])
        tracer_spectre(
            ax_uni, spec_ech_unilat,
            f"{num}. Spectre unilatéral du signal échantillonné (0 à {f_max/1000:g} kHz)",
            0, f_max, "tab:orange", fc_filtre=fc,
        )
        ligne += 1
        num += 1

    # Spectre bilatéral du signal échantillonné
    ax_bilat = fig.add_subplot(gs[ligne, :])
    tracer_spectre(
        ax_bilat, spec_ech_bilat,
        f"{num}. Spectre bilatéral du signal échantillonné (-{f_max/1000:g} à +{f_max/1000:g} kHz)",
        -f_max, f_max, "tab:red", fc_filtre=fc,
    )
    ligne += 1

    # Comparaison temporelle x(t), x[n] et y(t)
    if afficher_temporel:
        ax_t = fig.add_subplot(gs[ligne, :])
        tracer_comparaison_temporelle(ax_t, spec_orig, spec_rec, fs, composantes)

    if sauver_dossier:
        os.makedirs(sauver_dossier, exist_ok=True)
        fichier = os.path.join(sauver_dossier, f"{nom.replace(' ', '_')}.png")
        fig.savefig(fichier, dpi=140)
        print(f"  [Figure enregistrée : {fichier}]")

    plt.show()

    return {
        "nom": nom,
        "fs_khz": fs / 1000.0,
        "nyquist_khz": f_nyquist / 1000.0,
        "fc_khz": (fc / 1000.0) if fc is not None else None,
        "aliasing": etat_aliasing,
        "reconstruction": etat_reconstruct,
        "x_t": eq_orig,
        "y_t": eq_rec,
    }


# ==============================================================================
# 3. VÉRIFICATION NUMÉRIQUE PAR FFT (SUPERPOSÉE AUX RAIES THÉORIQUES)
# ==============================================================================

def verifier_par_fft(nom, dc, composantes, fs, N=1024, sauver_dossier=None):
    """
    Calcule la FFT normalisée de x[n] = x(n / fs) sur N échantillons et la
    compare aux raies théoriques exactes sur la bande de Nyquist [-fs/2, +fs/2).

    Note : en divisant |FFT(x)| par N, l'amplitude d'une raie complexe
    correspond directement à |X(f)| (A/2 pour un cosinus, DC pour f = 0).

    Retourne :
        dict contenant les métriques de précision de la FFT pour le résumé final.
    """
    n = np.arange(N)
    t = n / fs

    # Construction numérique de x[n]
    x = np.full_like(t, float(dc), dtype=float)
    for comp in composantes:
        A, f = comp[0], comp[1]
        phi = comp[2] if len(comp) == 3 else 0.0
        x += A * np.cos(2 * np.pi * f * t + phi)

    # Centrage de la fréquence nulle au milieu du spectre avec fftshift
    X = np.fft.fftshift(np.fft.fft(x)) / N
    freqs = np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / fs))

    # Spectre théorique sur la bande principale [-fs/2, +fs/2]
    spec_orig = spectre_bilateral_original(dc, composantes)
    theorie = spectre_bilateral_echantillonne(spec_orig, fs, fs / 2.0)

    # Écart absolu maximal entre l'amplitude FFT et la valeur théorique
    ecart_max = max(
        abs(abs(X[i]) - abs(theorie.get(round(float(f), 6), 0.0)))
        for i, f in enumerate(freqs)
    )
    delta_f = fs / N
    print(f"\n[FFT] {nom} : N = {N}, résolution Δf = {delta_f:.2f} Hz, écart max FFT/théorie = {ecart_max:.2e}")

    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    ax.plot(freqs / 1000.0, np.abs(X), color="tab:purple", linewidth=1.6, label="FFT numérique")

    f_th = sorted(theorie)
    ax.stem(
        [f / 1000.0 for f in f_th],
        [abs(theorie[f]) for f in f_th],
        linefmt="k:", markerfmt="ko", basefmt=" ",
        label="Raies théoriques exactes",
    )

    ax.set_title(f"Vérification FFT vs Théorie — {nom} (fs = {fs/1000:g} kHz, N = {N})",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Fréquence (kHz)")
    ax.set_ylabel("Amplitude |X(f)|")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend(fontsize=8)

    if sauver_dossier:
        os.makedirs(sauver_dossier, exist_ok=True)
        fig.savefig(os.path.join(sauver_dossier, f"FFT_{nom.replace(' ', '_')}.png"), dpi=140)

    plt.show()

    return {
        "nom": nom,
        "N": N,
        "delta_f": delta_f,
        "ecart_max": ecart_max,
    }


def afficher_resume_final(resultats_exercices, resultats_fft=None):
    """
    Affiche un bilan récapitulatif complet en fin d'exécution pour faciliter
    la synthèse orale et la correction du TD-02.
    """
    print("\n" + "=" * 78)
    print("RÉCAPITULATIF GÉNÉRAL — ANALYSE SPECTRALE & ÉCHANTILLONNAGE (TD-02)")
    print("=" * 78)

    for res in resultats_exercices:
        fc_str = f"{res['fc_khz']:g} kHz" if res["fc_khz"] is not None else "aucun"
        print(f"\n• {res['nom']} | fs = {res['fs_khz']:g} kHz | f_Nyquist = {res['nyquist_khz']:g} kHz | LPFi fc = {fc_str}")
        print(f"    - Aliasing       : {res['aliasing']}")
        print(f"    - Reconstruction : {res['reconstruction']}")
        print(f"    - x(t)           : {res['x_t']}")
        if res["y_t"] is not None:
            print(f"    - y(t)           : {res['y_t']}")

    if resultats_fft:
        print("\n--- Validation numérique par FFT ---")
        for fft_res in resultats_fft:
            print(
                f"  • {fft_res['nom']} : N = {fft_res['N']}, "
                f"Δf = {fft_res['delta_f']:.2f} Hz, "
                f"écart max FFT/théorie = {fft_res['ecart_max']:.2e}"
            )

    print("\n" + "=" * 78)


# ==============================================================================
# 4. EXERCICES DU TD-02 PRÉ-CONFIGURÉS
# ==============================================================================

if __name__ == "__main__":
    # Définir un chemin de dossier (ex. "figures_td02") pour exporter les images en PNG
    DOSSIER_EXPORT = None
    resultats_exercices = []
    resultats_fft = []

    # Exercice 1 : signal pur à 1 kHz (A = 5), échantillonné à fs = 8 kHz (Nyquist = 4 kHz)
    resultats_exercices.append(
        analyser_exercice(
            nom="Exercice 1",
            dc=0.0,
            composantes=[(5, 1000)],
            fs=8000,
            f_max=20000,
            fc=None,
            sauver_dossier=DOSSIER_EXPORT,
        )
    )

    # Exercice 2 : deux cosinus (2 kHz et 3 kHz < 4 kHz), pas d'aliasing, LPFi à fc = 4 kHz
    resultats_exercices.append(
        analyser_exercice(
            nom="Exercice 2",
            dc=0.0,
            composantes=[(5, 2000), (3, 3000)],
            fs=8000,
            f_max=20000,
            fc=4000,
            sauver_dossier=DOSSIER_EXPORT,
        )
    )

    # Exercice 3 : composante à 5 kHz > 4 kHz (fs/2) -> aliasing sur 3 kHz après LPFi à 4 kHz
    resultats_exercices.append(
        analyser_exercice(
            nom="Exercice 3",
            dc=0.0,
            composantes=[(5, 2000), (1, 5000)],
            fs=8000,
            f_max=20000,
            fc=4000,
            sauver_dossier=DOSSIER_EXPORT,
        )
    )

    # Exercice 4 : composante DC (1) + 2 kHz, 4 kHz (limite Nyquist) et 6 kHz (aliasing sur 2 kHz)
    resultats_exercices.append(
        analyser_exercice(
            nom="Exercice 4",
            dc=1.0,
            composantes=[(1, 2000), (2, 4000), (3, 6000)],
            fs=8000,
            f_max=40000,
            fc=6000,
            sauver_dossier=DOSSIER_EXPORT,
        )
    )

    # Validation numérique par FFT sur N = 1024 points pour l'exercice 4
    resultats_fft.append(
        verifier_par_fft(
            nom="Exercice 4",
            dc=1.0,
            composantes=[(1, 2000), (2, 4000), (3, 6000)],
            fs=8000,
            N=1024,
            sauver_dossier=DOSSIER_EXPORT,
        )
    )

    # Affichage du résumé final en console
    afficher_resume_final(resultats_exercices, resultats_fft)