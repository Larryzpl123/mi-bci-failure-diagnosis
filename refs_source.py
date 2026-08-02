"""
refs_source.py -- the SINGLE SOURCE OF TRUTH for every reference in the BCI manuscript.

WHY THIS EXISTS
---------------
The manuscript was desk-rejected by Journal of Neural Engineering on 2026-07-29, and one of
the two named reasons was the reference list: 13 entries, against a JNE median of 54.5 and a
floor of 23 across three years of motor-imagery papers. The rebuild targets Journal of
Neuroscience Methods, which uses AUTHOR-DATE (Harvard) style, not numeric.

Hand-maintaining a bibliography in a build script is how CA1 shipped a version whose title
page and reference list disagreed about a version number. So the references live here, in
structured form, and every consumer is generated:

    gen_references.py        ->  the Elsevier author-date reference list (alphabetical)
                             ->  in-text citation strings (narrative and parenthetical)
                             ->  a legacy [n] -> key map for converting the old body text
    convert_citations.py     ->  rewrites build_bci_docx.js body strings
    audit_manuscript.py      ->  checks cited <-> listed using the same keys

PROVENANCE
----------
Every DOI in this file was resolved individually against api.crossref.org/works/<DOI> (or
DataCite for arXiv preprints) on 2026-07-29 and returned a live record with matching
metadata. Entries with doi=None are the ones that genuinely have no DOI; see NO_DOI_REASON.

Do NOT add an entry without verifying it. `gen_references.py --verify` re-checks every DOI
against Crossref and exits non-zero on any that fails, so there is no excuse.

FIELD REFERENCE
---------------
    key        stable internal id, lowercase, firstauthor+year(+letter)
    authors    list of (family, "Initials.") tuples, in publication order
    year       int
    title      sentence case, exactly as published (INCLUDING published typos)
    container  journal / book / proceedings, Elsevier-abbreviated
    volume     str or None
    pages      str or None ("194-198", or an article number like "046030")
    doi        str or None
    kind       "article" | "chapter" | "book" | "inproceedings" | "preprint"
    publisher  for books/chapters only
    old        the numeric [n] this had in the SUBMITTED manuscript, or None if new
    tier       "E" essential | "O" optional | "W" watch-only, do not cite yet
    note       anything a future reader must know before quoting this entry
"""

NO_DOI_REASON = {
    "brunner2008": (
        "Competition technical description. Not in Crossref (queried by title and by "
        "author) and not in PubMed. No DOI was ever minted. This was ref [9] in the "
        "submitted manuscript. Either cite Tangermann et al. 2012 for the dataset "
        "instead, or keep it as a URL-only entry. DO NOT INVENT A DOI."
    ),
    "faller2015desc": (
        "Dataset description PDF hosted by the recording lab and mirrored by BNCI "
        "Horizon 2020. No DOI was ever minted for it. It is cited because it is the only "
        "READABLE source for the BNCI2015-001 consent statement: the IEEE paper is "
        "paywalled and its Zenodo OA copy was taken down in 2019. Cite it as a URL-only "
        "entry. DO NOT INVENT A DOI and do not attribute the sentence to faller2012 "
        "without first reading that paper."
    ),
    "muellerputz2008": (
        "Int. J. Bioelectromagnetism minted no DOIs. Not in Crossref, 0 hits in PubMed. "
        "The paper is real but the volume/page details could not be confirmed against any "
        "registry. Combrisson and Jerbi (2015) is verified and covers the same claim; "
        "prefer it. Kept here only so nobody re-adds it thinking it was an oversight."
    ),
}

REFS = [

# ============================================================================
# 1. FOUNDATIONS (added 2026-07-30 -- the draft cited this and it was missing)
# ============================================================================
dict(key="pfurtscheller1999", authors=[("Pfurtscheller","G."),("Lopes da Silva","F.H.")],
     year=1999,
     title="Event-related EEG/MEG synchronization and desynchronization: basic principles",
     container="Clin. Neurophysiol.", volume="110", pages="1842-1857",
     doi="10.1016/S1388-2457(99)00141-8", kind="article", old=None, tier="E",
     note="The canonical ERD/ERS reference. Family name is 'Lopes da Silva' (three words, "
          "no hyphen); Crossref confirms. In-text this is a two-author paper, so it is "
          "'Pfurtscheller and Lopes da Silva (1999)', never 'et al.'"),

# ============================================================================
# 1a. The phenomenon: BCI inefficiency / "illiteracy"
# ============================================================================
dict(key="vidaurre2010", authors=[("Vidaurre","C."),("Blankertz","B.")], year=2010,
     title="Towards a cure for BCI illiteracy",
     container="Brain Topogr.", volume="23", pages="194-198",
     doi="10.1007/s10548-009-0121-6", kind="article", old=4, tier="E",
     note="Nearest prior categorization (Cat I/II/III). Every category boundary is defined "
          "by a classifier outcome; ours is not. Do NOT write that prior work ignored "
          "heterogeneity -- it did not."),

dict(key="sannelli2019", authors=[("Sannelli","C."),("Vidaurre","C."),("Muller","K.-R."),
     ("Blankertz","B.")], year=2019,
     title="A large scale screening study with a SMR-based BCI: categorization of BCI users "
           "and differences in their SMR activity",
     container="PLOS ONE", volume="14", pages="e0207351",
     doi="10.1371/journal.pone.0207351", kind="article", old=None, tier="E",
     note="N=80, Cat I/II/III at scale (60/17.5/22.5%). ALREADY PUBLISHES the argument that "
          "failure must not be attributed to the user and that 'illiteracy' wording should "
          "be dropped. That is our Discussion's ethical position. Must be cited."),

dict(key="ahn2015", authors=[("Ahn","M."),("Jun","S.C.")], year=2015,
     title="Performance variation in motor imagery brain-computer interface: a brief review",
     container="J. Neurosci. Methods", volume="243", pages="103-110",
     doi="10.1016/j.jneumeth.2015.01.033", kind="article", old=None, tier="E",
     note="Published in the TARGET JOURNAL. Uses 'performance variation' as a third "
          "terminology option."),

dict(key="allison2010", authors=[("Allison","B.Z."),("Neuper","C.")], year=2010,
     title="Could anyone use a BCI?",
     container="Brain-Computer Interfaces: Applying Our Minds to Human-Computer Interaction",
     volume=None, pages="35-54", publisher="Springer, London",
     doi="10.1007/978-1-84996-272-8_3", kind="chapter", old=None, tier="E",
     note="The ~20% figure."),

dict(key="thompson2019", authors=[("Thompson","M.C.")], year=2019,
     title="Critiquing the concept of BCI illiteracy",
     container="Sci. Eng. Ethics", volume="25", pages="1217-1233",
     doi="10.1007/s11948-018-0061-1", kind="article", old=8, tier="E",
     note="Correct year is 2019 (online first 2018). Answer: the label is about THIS "
          "recording under THIS pipeline, never the person."),

dict(key="lee2019", authors=[("Lee","M.-H."),("Kwon","O.-Y."),("Kim","Y.-J."),("Kim","H.-K."),
     ("Lee","Y.-E."),("Williamson","J."),("Fazli","S."),("Lee","S.-W.")], year=2019,
     title="EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into "
           "BCI illiteracy",
     container="GigaScience", volume="8", pages="giz002",
     doi="10.1093/gigascience/giz002", kind="article", old=None, tier="E",
     note="Same subject can fail MI and succeed at SSVEP -> the label is paradigm-relative. "
          "ALSO the dataset paper for Lee2019_MI, the recommended second dataset. Its own "
          "CSP+LDA baseline is 70.1% (sess 1) / 72.2% (sess 2), 10-fold CV."),

dict(key="thielen2025", authors=[("Thielen","J.")], year=2025,
     title="Addressing BCI inefficiency in c-VEP-based BCIs: a comprehensive study of "
           "neurophysiological predictors, binary stimulus sequences, and user comfort",
     container="Biomed. Phys. Eng. Express", volume="11", pages="045017",
     doi="10.1088/2057-1976/ade316", kind="article", old=None, tier="O",
     note="2025 evidence the field has adopted 'inefficiency'."),

# ============================================================================
# 1b. Predictors of BCI performance -- what Step 1 competes with
# ============================================================================
dict(key="blankertz2010", authors=[("Blankertz","B."),("Sannelli","C."),("Halder","S."),
     ("Hammer","E.M."),("Kubler","A."),("Muller","K.-R."),("Curio","G."),("Dickhaus","T.")],
     year=2010,
     title="Neurophysiological predictor of SMR-based BCI performance",
     container="NeuroImage", volume="51", pages="1303-1309",
     doi="10.1016/j.neuroimage.2010.03.022", kind="article", old=5, tier="E",
     note="The r = .53 predictor our r = .89 is benchmarked against. State explicitly that "
          "the datasets differ."),

dict(key="jeunet2015", authors=[("Jeunet","C."),("N'Kaoua","B."),("Subramanian","S."),
     ("Hachet","M."),("Lotte","F.")], year=2015,
     title="Predicting mental imagery-based BCI performance from personality, cognitive "
           "profile and neurophysiological patterns",
     container="PLOS ONE", volume="10", pages="e0143962",
     doi="10.1371/journal.pone.0143962", kind="article", old=None, tier="E",
     note="A 2023 correction exists (10.1371/journal.pone.0282281). Cite the 2015 original."),

dict(key="park2024", authors=[("Park","H."),("Jun","S.C.")], year=2024,
     title="Connectivity study on resting-state EEG between motor imagery BCI-literate and "
           "BCI-illiterate groups",
     container="J. Neural Eng.", volume="21", pages="046042",
     doi="10.1088/1741-2552/ad6187", kind="article", old=None, tier="E",
     note="Their own finding that the answer changes with the connectivity metric chosen is "
          "a direct parallel to our preprocessing-dependence argument."),

dict(key="duan2026", authors=[("Duan","X."),("Xie","S."),("Cui","Y."),("Ji","T."),("Yan","H.")],
     year=2026,
     title="A neurophysiological stratification framework for intermediate motor imagery-BCI "
           "users based on independent event-related brain dynamics",
     container="Brain Sci.", volume="16", pages="202",
     doi="10.3390/brainsci16020202", kind="article", old=None, tier="E",
     note="Published FIVE MONTHS BEFORE our submission. Classifier-free stratification into "
          "four groups. Structurally our Step 1 without a confirm step. Stratifies by "
          "pattern, not cause."),

dict(key="marissenscueva2025", authors=[("Marissens Cueva","V."),("Bougrain","L."),
     ("Lotte","F."),("Rimbert","S.")], year=2025,
     title="Reliable predictor of BCI motor imagery performance using median nerve stimulation",
     container="J. Neural Eng.", volume="22", pages="026039",
     doi="10.1088/1741-2552/adc48d", kind="article", old=None, tier="E",
     note="rho -0.71. Distinguish: they need an extra stimulation recording, we need only "
          "the task data."),

dict(key="mannino2026", authors=[("Mannino","C."),("Sorrentino","P."),("Chavez","M."),
     ("Corsi","M.-C.")], year=2026,
     title="Neuronal avalanches as a predictive biomarker for guiding tailored BCI training "
           "programs",
     container="Imaging Neurosci.", volume="4", pages="IMAG.a.1259",
     doi="10.1162/imag.a.1259", kind="article", old=None, tier="E",
     note="Predicts WHETHER a user will fail, never WHY. That gap is where we sit."),

dict(key="hammer2012", authors=[("Hammer","E.M."),("Halder","S."),("Blankertz","B."),
     ("Sannelli","C."),("Dickhaus","T."),("Kleih","S."),("Muller","K.-R."),("Kubler","A.")],
     year=2012,
     title="Psychological predictors of SMR-BCI performance",
     container="Biol. Psychol.", volume="89", pages="80-86",
     doi="10.1016/j.biopsycho.2011.09.006", kind="article", old=None, tier="O"),

dict(key="ahn2013", authors=[("Ahn","M."),("Cho","H."),("Ahn","S."),("Jun","S.C.")], year=2013,
     title="High theta and low alpha powers may be indicative of BCI-illiteracy in motor imagery",
     container="PLoS ONE", volume="8", pages="e80886",
     doi="10.1371/journal.pone.0080886", kind="article", old=None, tier="O"),

dict(key="zhang2015", authors=[("Zhang","R."),("Xu","P."),("Chen","R."),("Li","F."),("Guo","L."),
     ("Li","P."),("Zhang","T."),("Yao","D.")], year=2015,
     title="Predicting inter-session performance of SMR-based brain-computer interface using "
           "the spectral entropy of resting-state EEG",
     container="Brain Topogr.", volume="28", pages="680-690",
     doi="10.1007/s10548-015-0429-3", kind="article", old=None, tier="O"),

dict(key="corsi2020", authors=[("Corsi","M.-C."),("Chavez","M."),("Schwartz","D."),
     ("George","N."),("Hugueville","L."),("Kahn","A.E."),("Dupont","S."),("Bassett","D.S.")],
     year=2020,
     title="Functional disconnection of associative cortical areas predicts performance "
           "during BCI training",
     container="NeuroImage", volume="209", pages="116500",
     doi="10.1016/j.neuroimage.2019.116500", kind="article", old=None, tier="O"),

# ============================================================================
# 1c. Separability as a measured quantity -- the closest prior art
# ============================================================================
dict(key="lotte2018skills", authors=[("Lotte","F."),("Jeunet","C.")], year=2018,
     title="Defining and quantifying users' mental imagery-based BCI skills: a first step",
     container="J. Neural Eng.", volume="15", pages="046030",
     doi="10.1088/1741-2552/aac577", kind="article", old=12, tier="E",
     note="READ IN FULL 2026-08-01 (HAL author version, hal-01846434, 38 pp). CRITICAL: their classDis (Eq. 6) IS our separability index. For two classes, delta_R(class means) divided by the mean within-class Riemannian dispersion is the IDENTICAL expression to separability_ratio() in phase2_separability.py -- same distance, same Riemannian mean, same first-order dispersion. So on BNCI2015-001 and Lee2019 our index IS classDis; on 2a it is a variant (we average PAIRWISE class-mean distances, their multiclass Eq. 7 measures each class mean against the grand mean). The index must be ATTRIBUTED, not introduced. What they did NOT do, checked against the whole Results section: they never correlate classDis with classification performance ACROSS subjects. Their analyses are metric trajectories over runs and sessions (ANOVAs), subject case studies, and correlations with Mental Rotation Test scores (classDis r = .125 ns on dataset 1, r = .609 p<.05 on dataset 2). n = 20 (2-class, single session) and n = 17 (3-class, 6 sessions), both own-lab data. No cross-session evaluation, no public cohorts. THAT is the gap our step 1 fills. Also: classStab (Eq. 9) is the UNNORMALIZED metric ivanov2026 criticizes, and that critique does NOT apply to classDis, so do not build the they-did-not-normalize argument. Full analysis in materials_to_write/20_lotte_jeunet_check.md."),

dict(key="ivanov2023", authors=[("Ivanov","N."),("Chau","T.")], year=2023,
     title="Riemannian geometry-based metrics to measure and reinforce user performance "
           "changes during brain-computer interface user training",
     container="Front. Comput. Neurosci.", volume="17", pages="1108889",
     doi="10.3389/fncom.2023.1108889", kind="article", old=13, tier="E",
     note="Publishes classDistinct, a Riemannian class-separability metric, EXPLICITLY as a "
          "classifier-independent performance measure. If our Methods frames the index as "
          "novel in construction, this is the citation a reviewer produces."),

dict(key="ivanov2023corr", authors=[("Ivanov","N."),("Chau","T.")], year=2023,
     title="Corrigendum: Riemannian geometry-based metrics to measure and reinforce user "
           "performance changes during brain-computer interface user training",
     container="Front. Comput. Neurosci.", volume="17", pages="1286681",
     doi="10.3389/fncom.2023.1286681", kind="article", old=None, tier="E",
     note="Cite alongside ivanov2023. A reference checker flags the uncorrected version."),

dict(key="ivanov2024", authors=[("Ivanov","N."),("Chau","T.")], year=2024,
     title="Riemannian geometry metric-based visual feedback for BCI user training: towards "
           "exploratory learning of motor imagery",
     container="Brain-Appar. Commun.", volume="3", pages="2366193",
     doi="10.1080/27706710.2024.2366193", kind="article", old=None, tier="E"),

dict(key="yamamoto2022", authors=[("Yamamoto","M.S."),("Lotte","F."),("Yger","F."),
     ("Chevallier","S.")], year=2022,
     title="Class-distinctiveness-based frequency band selection on the Riemannian manifold "
           "for oscillatory activity-based BCIs",
     container="Proc. 44th Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC)",
     volume=None, pages="3690-3693",
     doi="10.1109/EMBC48229.2022.9871820", kind="inproceedings", old=None, tier="E",
     note="THE NEAREST PUBLISHED CONSTRUCTION to our index: inter-class distance over "
          "intra-class variance on the SPD manifold. Applied to band selection; biggest "
          "gains on initially low-accuracy subjects. Distinguish in the TEXT, not in a "
          "rebuttal."),

dict(key="kalaganis2020", authors=[("Kalaganis","F.P."),("Laskaris","N.A."),
     ("Chatzilari","E."),("Nikolopoulos","S."),("Kompatsiaris","I.")], year=2020,
     title="A Riemannian geometry approach to reduced and discriminative covariance "
           "estimation in brain computer interfaces",
     container="IEEE Trans. Biomed. Eng.", volume="67", pages="245-255",
     doi="10.1109/TBME.2019.2912066", kind="article", old=None, tier="E",
     note="Maximizes a class-separability functional on the SPD manifold, as an objective "
          "for sensor selection."),

dict(key="naeem2006", authors=[("Naeem","M."),("Brunner","C."),("Leeb","R."),
     ("Graimann","B."),("Pfurtscheller","G.")], year=2006,
     title="Seperability of four-class motor imagery data using independent components analysis",
     container="J. Neural Eng.", volume="3", pages="208-216",
     doi="10.1088/1741-2560/3/3/003", kind="article", old=7, tier="E",
     note="KEEP THE PUBLISHED MISSPELLING 'Seperability' in the title. Their 'separability' "
          "is never defined beyond classifier accuracy -> the foil for our classifier-free "
          "definition. Their Table 1 validates our artifact counts. They kept all trials "
          "(justifies variant A) and excluded S6 (highest artifacts, 24.7%)."),

dict(key="sadatnejad2022", authors=[("Sadatnejad","K."),("Lotte","F.")], year=2022,
     title="Riemannian channel selection for BCI with between-session non-stationarity "
           "reduction capabilities",
     container="IEEE Trans. Neural Syst. Rehabil. Eng.", volume="30", pages="1158-1171",
     doi="10.1109/TNSRE.2022.3167262", kind="article", old=None, tier="O"),

dict(key="peterson2025", authors=[("Peterson","V."),("Spagnolo","V."),("Galvan","C.M."),
     ("Nieto","N."),("Spies","R.D."),("Milone","D.H.")], year=2025,
     title="Towards subject-centered co-adaptive BCIs based on backward optimal transport",
     container="J. Neural Eng.", volume="22", pages="046006",
     doi="10.1088/1741-2552/addb7a", kind="article", old=None, tier="E",
     note="Validates a new skill metric AGAINST 'Riemannian distinctiveness metrics', i.e. "
          "treats Riemannian separability as an accepted reference standard."),

dict(key="ivanov2026", authors=[("Ivanov","N."),("Wong","M."),("Chau","T.")], year=2026,
     title="A multi-class intra-trial trajectory analysis technique to visualize and "
           "quantify variability of mental imagery EEG signals",
     container="Int. J. Neural Syst.", volume="36", pages="2550075",
     doi="10.1142/s0129065725500753", kind="article", old=None, tier="E",
     note="READ IN FULL 2026-08-01 (all 24 pages). Crossref: online 2025-11-26, print "
          "issue 36(02) Feb 2026 -- cite 2026, the VOR; a reference manager fed the "
          "online-first record will say 2025. Open Access CC BY-NC-ND 4.0. A CLOSE RELATIVE OF OUR "
          "SEPARABILITY INDEX (but lotte2018skills' classDis is closer -- it is the "
          "same formula). Their InterTrialVar (Eq. 8) is "
          "trace(within-task cov) / trace(pooled cov) = W/(W+B) = 1/(1 + B/W), i.e. a "
          "strictly DECREASING MONOTONE FUNCTION of our between/within ratio -- not merely "
          "analogous. Concede the normalization principle; what is ours is WHERE the ratio "
          "is computed: on the SPD manifold between per-class Frechet means with geodesic "
          "distances, versus their (K-1)-dim Euclidean subspace built from unsupervised "
          "K-means centroids in the tangent space. Their n = 14 adolescents, three-class "
          "MENTAL imagery (not motor only), each participant a different task triple; "
          "r = .836 (InterTaskDiff) and -.781 (InterTrialVar) vs RWCA, Bonferroni over six "
          "comparisons -- but 95% CIs [+.55,+.95] and [-.93,-.43], wider than our pooled "
          "[+.51,+.77] at n = 75. TWO FURTHER USES: (i) Sec. 4.2 shows classStability "
          "(= lotte2018skills) fails BETWEEN subjects (r = .232, p = 1.0, ns) precisely "
          "because it is unnormalized -- a published warrant for including a between-class "
          "term; (ii) Sec. 4.4.1 proposes using these metrics to choose a decoder per user "
          "and never tests it, the same untested proposal as barbaste2026. Sec. 4.4.4 also "
          "shows artifacts the Riemannian potato missed -- usable when defending why we "
          "keep all 54 Lee2019 subjects. Their dataset paper is Ivanov, Lio & Chau, "
          "J. Neural Eng. 20(6) 066037 (2023); cite THAT for the data. Code: "
          "github.com/nivanov94/MindScoPy. Full analysis in "
          "materials_to_write/19_ivanov_check.md."),

# ============================================================================
# 1d. Individual vs group inference -- currently uncited, and it is the core argument
# ============================================================================
dict(key="fisher2018", authors=[("Fisher","A.J."),("Medaglia","J.D."),("Jeronimus","B.F.")],
     year=2018,
     title="Lack of group-to-individual generalizability is a threat to human subjects research",
     container="Proc. Natl. Acad. Sci. U.S.A.", volume="115", pages="E6106-E6115",
     doi="10.1073/pnas.1711978115", kind="article", old=None, tier="E",
     note="THE formal warrant for rejecting a group t-test in favour of per-subject "
          "permutation. Group statistics can be quantitatively wrong about every individual."),

dict(key="molenaar2004", authors=[("Molenaar","P.C.M.")], year=2004,
     title="A manifesto on psychology as idiographic science: bringing the person back into "
           "scientific psychology, this time forever",
     container="Measurement", volume="2", pages="201-218",
     doi="10.1207/s15366359mea0204_1", kind="article", old=None, tier="E",
     note="Ergodicity: group averages generalize to individuals only under conditions EEG "
          "does not meet."),

dict(key="kievit2013", authors=[("Kievit","R.A."),("Frankenhuis","W.E."),("Waldorp","L.J."),
     ("Borsboom","D.")], year=2013,
     title="Simpson's paradox in psychological science: a practical guide",
     container="Front. Psychol.", volume="4", pages="513",
     doi="10.3389/fpsyg.2013.00513", kind="article", old=None, tier="E",
     note="The mechanism by which a null group effect coexists with real per-subject "
          "effects. The S5 case in one sentence."),

dict(key="smith2018", authors=[("Smith","P.L."),("Little","D.R.")], year=2018,
     title="Small is beautiful: in defense of the small-N design",
     container="Psychon. Bull. Rev.", volume="25", pages="2083-2101",
     doi="10.3758/s13423-018-1451-8", kind="article", old=None, tier="E",
     note="Pre-empts 'N=9 is too small': defends per-subject designs with many trials per "
          "subject. Dataset 2a is 288 trials/subject/session."),

dict(key="barbaste2026", authors=[("Barbaste","P."),("Oullier","O."),("Vasques","X.")],
     year=2026,
     title="Subject-level heterogeneity in EEG motor imagery decoding: a large-scale "
           "benchmark and portfolio-based reduction of the search space",
     container="arXiv:2607.22778", volume=None, pages=None,
     doi="10.48550/arXiv.2607.22778", kind="preprint", old=None, tier="E",
     note="Posted 2026-07-24 (v1), updated 2026-07-28; DOI resolved against DataCite "
          "2026-08-01, all fields matching. 216,714 raw EVALUATION ROWS -- NOT "
          "pipeline configurations; verified verbatim against the arXiv abstract "
          "2026-08-02, they aggregate to 44,928 / 109,000 / 4,192 subject-level "
          "observations -- over Cho2017 (52), "
          "PhysionetMI (109) and Zhou2016 (4). THE closest paper to our framing and it "
          "must be cited: 42 distinct winning pipelines across 52 subjects, 93 across "
          "109, and 'no single end-to-end pipeline can be considered universally "
          "optimal'. CONCEDE that; do not re-derive it as a finding. What it does NOT "
          "do, stated twice in its own text: it 'does not assess cross-session "
          "robustness', and its future work names cross-session evaluation as 'a first "
          "priority' -- which is where our contribution lives. It also has no "
          "per-subject permutation test (its inference unit is the pipeline, not the "
          "subject), no failure taxonomy, and no classifier-free predictor; its datasets "
          "are disjoint from ours. NEIGHBOUR, NOT ALLY: it supports 'decoder choice is "
          "subject-dependent' and says nothing about whether a decoder can rescue a "
          "cross-session failure, so do not cite it as evidence for the recovery claim. "
          "PREPRINT: re-check for a version of record immediately before submission -- "
          "the sentences quoted above may be hedged or removed in review. Full boundary "
          "analysis in materials_to_write/17_novelty_boundary.md."),

# ============================================================================
# 1e. The treatment literature we position against
# ============================================================================
dict(key="vidaurre2011", authors=[("Vidaurre","C."),("Sannelli","C."),("Muller","K.-R."),
     ("Blankertz","B.")], year=2011,
     title="Co-adaptive calibration to improve BCI efficiency",
     container="J. Neural Eng.", volume="8", pages="025009",
     doi="10.1088/1741-2560/8/2/025009", kind="article", old=None, tier="E",
     note="The canonical co-adaptive treatment. Note it already used 'efficiency' in 2011."),

dict(key="roc2021", authors=[("Roc","A."),("Pillette","L."),("Mladenovic","J."),
     ("Benaroch","C."),("N'Kaoua","B."),("Jeunet","C."),("Lotte","F.")], year=2021,
     title="A review of user training methods in brain computer interfaces based on mental tasks",
     container="J. Neural Eng.", volume="18", pages="011002",
     doi="10.1088/1741-2552/abca17", kind="article", old=None, tier="E"),

dict(key="he2020", authors=[("He","H."),("Wu","D.")], year=2020,
     title="Transfer learning for brain-computer interfaces: a Euclidean space data "
           "alignment approach",
     container="IEEE Trans. Biomed. Eng.", volume="67", pages="399-410",
     doi="10.1109/TBME.2019.2913914", kind="article", old=None, tier="E"),

dict(key="kim2023", authors=[("Kim","D.-H."),("Shin","D.-H."),("Kam","T.-E.")], year=2023,
     title="Bridging the BCI illiteracy gap: a subject-to-subject semantic style transfer "
           "for EEG-based motor imagery classification",
     container="Front. Hum. Neurosci.", volume="17", pages="1194751",
     doi="10.3389/fnhum.2023.1194751", kind="article", old=2, tier="E",
     note="Evaluated on 2a and 2b, i.e. our exact data. CLAUDE.md flags that this entry's "
          "numbers were taken from records, not re-read from source. RE-READ BEFORE QUOTING."),

dict(key="wang2021", authors=[("Wang","T."),("Du","S."),("Dong","E.")], year=2021,
     title="A novel method to reduce the motor imagery BCI illiteracy",
     container="Med. Biol. Eng. Comput.", volume="59", pages="2205-2217",
     doi="10.1007/s11517-021-02449-0", kind="article", old=1, tier="E",
     note="CLAUDE.md flags that this entry's numbers were taken from records, not re-read "
          "from source. RE-READ BEFORE QUOTING."),

dict(key="tibrewal2022", authors=[("Tibrewal","N."),("Leeuwis","N."),("Alimardani","M.")],
     year=2022,
     title="Classification of motor imagery EEG using deep learning increases performance "
           "in inefficient BCI users",
     container="PLOS ONE", volume="17", pages="e0268880",
     doi="10.1371/journal.pone.0268880", kind="article", old=None, tier="E",
     note="DIRECT evidence that a stronger decoder recovers some low performers -- our "
          "'methodological failure' mechanism, demonstrated by someone else without the "
          "attribution framing. Cite it or a reviewer will."),

dict(key="guan2019", authors=[("Guan","S."),("Zhao","K."),("Yang","S.")], year=2019,
     title="Motor imagery EEG classification based on decision tree framework and "
           "Riemannian geometry",
     container="Comput. Intell. Neurosci.", volume="2019", pages="5627156",
     doi="10.1155/2019/5627156", kind="article", old=3, tier="O",
     note="WORD-COLLISION TRAP: their 'nonseparable region' means classifier-misclassified; "
          "ours means classifier-free measured. Do not let the words blur."),

# ============================================================================
# 2a. Dataset and provenance
# ============================================================================
dict(key="tangermann2012", authors=[("Tangermann","M."),("Muller","K.-R."),("Aertsen","A."),
     ("Birbaumer","N."),("Braun","C."),("Brunner","C."),("Leeb","R."),("Mehring","C.")],
     year=2012,
     title="Review of the BCI Competition IV",
     container="Front. Neurosci.", volume="6", pages="55",
     doi="10.3389/fnins.2012.00055", kind="article", old=10, tier="E",
     note="The citable dataset-2a description, the competition leaderboard (Ang .57, "
          "Guangquan .52, Song .31, Coyle .30, Wu .29), and the event-code table "
          "(769-772 cues, 1023 rejected trial, 1072 eye movement)."),

dict(key="schlogl2005", authors=[("Schlogl","A."),("Lee","F."),("Bischof","H."),
     ("Pfurtscheller","G.")], year=2005,
     title="Characterization of four-class motor imagery EEG data for the BCI-competition 2005",
     container="J. Neural Eng.", volume="2", pages="L14-L22",
     doi="10.1088/1741-2560/2/4/L02", kind="article", old=None, tier="E"),

dict(key="jayaram2018", authors=[("Jayaram","V."),("Barachant","A.")], year=2018,
     title="MOABB: trustworthy algorithm benchmarking for BCIs",
     container="J. Neural Eng.", volume="15", pages="066011",
     doi="10.1088/1741-2552/aadea0", kind="article", old=None, tier="E",
     note="We load BNCI2014_001 through MOABB. Data-provenance citation."),

dict(key="faller2015desc", authors=[("Faller","J."),("Vidaurre","C."),
     ("Solis-Escalante","T."),("Neuper","C."),("Scherer","R.")], year=2015,
     title="Autocalibration and recurrent adaptation: towards a plug and play online "
           "ERD-BCI (data set description)",
     # The URL rides in the container because format_entry() only appends a DOI, and a
     # URL-only source that prints no URL is unfindable -- which defeats citing it.
     container="Institute for Knowledge Discovery, Graz University of Technology. "
               "https://lampx.tugraz.at/~bci/database/001-2015/description.pdf",
     volume=None, pages=None,
     doi=None, kind="techreport", old=None, tier="E",
     note="THE CONSENT CITATION FOR BNCI2015-001. 'All participants gave written, "
          "informed consent' appears in THIS document (Section 3.4), not in a source we "
          "can read: the IEEE paper (faller2012) is paywalled, and its only OA copy on "
          "Zenodo was taken down in 2019. Title, five-author list, date 2015-01-22 and "
          "issuing institute verified against the PDF itself 2026-08-02. "
          "https://lampx.tugraz.at/~bci/database/001-2015/description.pdf "
          "NO DOI EXISTS -- it is a dataset description hosted by the recording lab."),

dict(key="brunner2011", authors=[("Brunner","C."),("Billinger","M."),("Vidaurre","C."),
     ("Neuper","C.")], year=2011,
     title="A comparison of univariate, vector, bilinear autoregressive, and band power "
           "features for brain-computer interfaces",
     container="Med. Biol. Eng. Comput.", volume="49", pages="1337-1346",
     doi="10.1007/s11517-011-0828-x", kind="article", old=None, tier="E",
     note="THE ETHICS CITATION FOR DATASET 2a, found 2026-08-02. Neither the Brunner et "
          "al. (2008) description PDF nor the Data Set 2a section of Tangermann et al. "
          "(2012) says anything about consent or ethics -- the consent/IRB sentence in "
          "Tangermann belongs to Data Set 4 (Harborview ECoG) and must NOT be transferred. "
          "This paper, same first author, same lab (Laboratory of BCIs, Institute for "
          "Knowledge Discovery, TU Graz), uses the SAME recordings ('data set 2a from the "
          "BCI Competition IV ... nine users over two sessions each') and states: 'The "
          "data was recorded with prior consent of all participants, and the study "
          "conformed to guidelines established by the local ethics commission.' Verified "
          "against PubMed/PMC 2026-08-02 (PMID 21947797, PMC3208819). CAVEAT: it says "
          "'prior consent', not 'written'; and it names no specific ethics body."),

dict(key="brunner2008", authors=[("Brunner","C."),("Leeb","R."),("Muller-Putz","G.R."),
     ("Schlogl","A."),("Pfurtscheller","G.")], year=2008,
     title="BCI Competition 2008 - Graz data set A",
     container="Institute for Knowledge Discovery, Graz University of Technology",
     volume=None, pages="1-6",
     doi=None, kind="techreport", old=9, tier="O",
     note="NO DOI EXISTS. See NO_DOI_REASON. Prefer tangermann2012 for the dataset."),

# ============================================================================
# 2b. CSP and its variants
# ============================================================================
dict(key="koles1990", authors=[("Koles","Z.J."),("Lazar","M.S."),("Zhou","S.Z.")], year=1990,
     title="Spatial patterns underlying population differences in the background EEG",
     container="Brain Topogr.", volume="2", pages="275-284",
     doi="10.1007/BF01129656", kind="article", old=None, tier="E"),

dict(key="ramoser2000", authors=[("Ramoser","H."),("Muller-Gerking","J."),
     ("Pfurtscheller","G.")], year=2000,
     title="Optimal spatial filtering of single trial EEG during imagined hand movement",
     container="IEEE Trans. Rehabil. Eng.", volume="8", pages="441-446",
     doi="10.1109/86.895946", kind="article", old=None, tier="E",
     note="The canonical CSP-for-motor-imagery formulation our baseline implements."),

dict(key="blankertz2008", authors=[("Blankertz","B."),("Tomioka","R."),("Lemm","S."),
     ("Kawanabe","M."),("Muller","K.-R.")], year=2008,
     title="Optimizing spatial filters for robust EEG single-trial analysis",
     container="IEEE Signal Process. Mag.", volume="25", pages="41-56",
     doi="10.1109/MSP.2008.4408441", kind="article", old=None, tier="E",
     note="CSP performance hinges on band, time window and covariance regularization. "
          "Direct support for the non-invariance limitation."),

dict(key="lotte2011", authors=[("Lotte","F."),("Guan","C.")], year=2011,
     title="Regularizing common spatial patterns to improve BCI designs: unified theory and "
           "new algorithms",
     container="IEEE Trans. Biomed. Eng.", volume="58", pages="355-362",
     doi="10.1109/TBME.2010.2082539", kind="article", old=None, tier="E",
     note="THE reference for the Phase 3f ledoit_wolf attenuation."),

dict(key="samek2014", authors=[("Samek","W."),("Kawanabe","M."),("Muller","K.-R.")], year=2014,
     title="Divergence-based framework for common spatial patterns algorithms",
     container="IEEE Rev. Biomed. Eng.", volume="7", pages="50-72",
     doi="10.1109/RBME.2013.2290621", kind="article", old=None, tier="E",
     note="CSP is a family, not a fixed answer."),

dict(key="ang2008", authors=[("Ang","K.K."),("Chin","Z.Y."),("Zhang","H."),("Guan","C.")],
     year=2008,
     title="Filter Bank Common Spatial Pattern (FBCSP) in brain-computer interface",
     container="Proc. IEEE Int. Jt. Conf. Neural Netw. (IJCNN)", volume=None, pages="2390-2397",
     doi="10.1109/IJCNN.2008.4634130", kind="inproceedings", old=None, tier="E"),

dict(key="ang2012", authors=[("Ang","K.K."),("Chin","Z.Y."),("Wang","C."),("Guan","C."),
     ("Zhang","H.")], year=2012,
     title="Filter bank common spatial pattern algorithm on BCI Competition IV Datasets 2a and 2b",
     container="Front. Neurosci.", volume="6", pages="39",
     doi="10.3389/fnins.2012.00039", kind="article", old=11, tier="E",
     note="Table 2 CSP column is the baseline comparator: mean .503 vs our .494, paired "
          "t p = .763, per-subject r = .928. Their FBCSP-vs-CSP group t-test is p = .059 "
          "n.s. DO NOT print their S5 pair (.222 -> .417) beside ours (.282 -> .546); "
          "different bands. Use the whole column."),

dict(key="novi2007", authors=[("Novi","Q."),("Guan","C."),("Dat","T.H."),("Xue","P.")],
     year=2007,
     title="Sub-band common spatial pattern (SBCSP) for brain-computer interface",
     container="Proc. 3rd Int. IEEE/EMBS Conf. Neural Eng.", volume=None, pages="204-207",
     doi="10.1109/CNE.2007.369647", kind="inproceedings", old=None, tier="O"),

# ============================================================================
# 2c. Riemannian geometry and the SPD manifold
# ============================================================================
dict(key="barachant2012", authors=[("Barachant","A."),("Bonnet","S."),("Congedo","M."),
     ("Jutten","C.")], year=2012,
     title="Multiclass brain-computer interface classification by Riemannian geometry",
     container="IEEE Trans. Biomed. Eng.", volume="59", pages="920-928",
     doi="10.1109/TBME.2011.2172210", kind="article", old=None, tier="E",
     note="The MDM classifier used as the Step-2 control."),

dict(key="barachant2013", authors=[("Barachant","A."),("Bonnet","S."),("Congedo","M."),
     ("Jutten","C.")], year=2013,
     title="Classification of covariance matrices using a Riemannian-based kernel for BCI "
           "applications",
     container="Neurocomputing", volume="112", pages="172-178",
     doi="10.1016/j.neucom.2012.12.039", kind="article", old=None, tier="E",
     note="Tangent-space mapping: the standard alternative to MDM a reviewer will ask why "
          "we did not run."),

dict(key="barachant2010", authors=[("Barachant","A."),("Bonnet","S."),("Congedo","M."),
     ("Jutten","C.")], year=2010,
     title="Common spatial pattern revisited by Riemannian geometry",
     container="Proc. IEEE Int. Workshop Multimedia Signal Process. (MMSP)",
     volume=None, pages="472-476",
     doi="10.1109/MMSP.2010.5662067", kind="inproceedings", old=None, tier="E",
     note="UNDERWRITES the Discussion claim directly: CSP is a geometric object with "
          "different invariances from AIRM, which is why Step 2 inherits preprocessing "
          "dependence and Step 1 does not."),

dict(key="congedo2017", authors=[("Congedo","M."),("Barachant","A."),("Bhatia","R.")],
     year=2017,
     title="Riemannian geometry for EEG-based brain-computer interfaces: a primer and a review",
     container="Brain-Comput. Interfaces", volume="4", pages="155-174",
     doi="10.1080/2326263X.2017.1297192", kind="article", old=None, tier="E",
     note="FIRST AUTHOR IS CONGEDO, not Barachant. Canonical statement of affine invariance "
          "and of the positive-definiteness requirement the epsilon guard exists for."),

dict(key="congedo2013", authors=[("Congedo","M."),("Barachant","A."),("Andreev","A.")],
     year=2013,
     title="A new generation of brain-computer interface based on Riemannian geometry",
     container="arXiv:1310.8115", volume=None, pages=None,
     doi="10.48550/arXiv.1310.8115", kind="preprint", old=6, tier="O",
     note="FIRST AUTHOR IS CONGEDO. This was ref [6]. It is a PREPRINT; congedo2017 is the "
          "peer-reviewed statement of the same material and is the better citation."),

dict(key="yger2017", authors=[("Yger","F."),("Berar","M."),("Lotte","F.")], year=2017,
     title="Riemannian approaches in brain-computer interfaces: a review",
     container="IEEE Trans. Neural Syst. Rehabil. Eng.", volume="25", pages="1753-1762",
     doi="10.1109/TNSRE.2016.2627016", kind="article", old=None, tier="E"),

dict(key="moakher2005", authors=[("Moakher","M.")], year=2005,
     title="A differential geometric approach to the geometric mean of symmetric "
           "positive-definite matrices",
     container="SIAM J. Matrix Anal. Appl.", volume="26", pages="735-747",
     doi="10.1137/S0895479803436937", kind="article", old=None, tier="E",
     note="Existence and uniqueness of the geometric (Frechet) mean computed per class."),

dict(key="pennec2006", authors=[("Pennec","X."),("Fillard","P."),("Ayache","N.")], year=2006,
     title="A Riemannian framework for tensor computing",
     container="Int. J. Comput. Vis.", volume="66", pages="41-66",
     doi="10.1007/s11263-005-3222-z", kind="article", old=None, tier="E",
     note="The affine-invariant metric, geodesic distance, and Frechet mean on SPD matrices "
          "as one citable framework."),

dict(key="karcher1977", authors=[("Karcher","H.")], year=1977,
     title="Riemannian center of mass and mollifier smoothing",
     container="Commun. Pure Appl. Math.", volume="30", pages="509-541",
     doi="10.1002/cpa.3160300502", kind="article", old=None, tier="E",
     note="Cite alongside moakher2005 if the term 'Karcher mean' is used anywhere."),

dict(key="bhatia2009", authors=[("Bhatia","R.")], year=2009,
     title="Positive definite matrices",
     container=None, volume=None, pages=None, publisher="Princeton University Press, Princeton, NJ",
     doi="10.1515/9781400827787", kind="book", old=None, tier="E"),

dict(key="arsigny2007", authors=[("Arsigny","V."),("Fillard","P."),("Pennec","X."),
     ("Ayache","N.")], year=2007,
     title="Geometric means in a novel vector space structure on symmetric "
           "positive-definite matrices",
     container="SIAM J. Matrix Anal. Appl.", volume="29", pages="328-347",
     doi="10.1137/050637996", kind="article", old=None, tier="E",
     note="The log-Euclidean alternative. Lets us say WHY we chose AIRM (affine invariance) "
          "over the cheaper metric that lacks it."),

dict(key="arsigny2006", authors=[("Arsigny","V."),("Fillard","P."),("Pennec","X."),
     ("Ayache","N.")], year=2006,
     title="Log-Euclidean metrics for fast and simple calculus on diffusion tensors",
     container="Magn. Reson. Med.", volume="56", pages="411-421",
     doi="10.1002/mrm.20965", kind="article", old=None, tier="O"),

dict(key="fletcher2004", authors=[("Fletcher","P.T."),("Lu","C."),("Pizer","S.M."),
     ("Joshi","S.")], year=2004,
     title="Principal geodesic analysis for the study of nonlinear statistics of shape",
     container="IEEE Trans. Med. Imaging", volume="23", pages="995-1005",
     doi="10.1109/TMI.2004.831793", kind="article", old=None, tier="O",
     note="Precedent for doing STATISTICS rather than classification on a manifold. "
          "Exactly our framing."),

dict(key="congedo2015", authors=[("Congedo","M."),("Afsari","B."),("Barachant","A."),
     ("Moakher","M.")], year=2015,
     title="Approximate joint diagonalization and geometric mean of symmetric positive "
           "definite matrices",
     container="PLoS ONE", volume="10", pages="e0121423",
     doi="10.1371/journal.pone.0121423", kind="article", old=None, tier="O"),

# ============================================================================
# 2d. Covariance estimation
# ============================================================================
dict(key="chen2010", authors=[("Chen","Y."),("Wiesel","A."),("Eldar","Y.C."),("Hero","A.O.")],
     year=2010,
     title="Shrinkage algorithms for MMSE covariance estimation",
     container="IEEE Trans. Signal Process.", volume="58", pages="5016-5029",
     doi="10.1109/TSP.2010.2053029", kind="article", old=None, tier="E",
     note="The OAS estimator used for every per-trial covariance. PRIMARY SOURCE, not the "
          "scikit-learn docs."),

dict(key="ledoit2004", authors=[("Ledoit","O."),("Wolf","M.")], year=2004,
     title="A well-conditioned estimator for large-dimensional covariance matrices",
     container="J. Multivar. Anal.", volume="88", pages="365-411",
     doi="10.1016/S0047-259X(03)00096-4", kind="article", old=None, tier="E",
     note="The exact shrinkage estimator under which S5's delta-kappa significance "
          "attenuates in Phase 3f. Cannot report that result without this."),

dict(key="engemann2015", authors=[("Engemann","D.A."),("Gramfort","A.")], year=2015,
     title="Automated model selection in covariance estimation and spatial whitening of MEG "
           "and EEG signals",
     container="NeuroImage", volume="108", pages="328-342",
     doi="10.1016/j.neuroimage.2014.12.040", kind="article", old=None, tier="E",
     note="The EEG-specific answer to 'why not just pick one estimator'. Backs the Phase 2b "
          "sweep."),

dict(key="blankertz2011", authors=[("Blankertz","B."),("Lemm","S."),("Treder","M."),
     ("Haufe","S."),("Muller","K.-R.")], year=2011,
     title="Single-trial analysis and classification of ERP components: a tutorial",
     container="NeuroImage", volume="56", pages="814-825",
     doi="10.1016/j.neuroimage.2010.06.048", kind="article", old=None, tier="O"),

dict(key="schafer2005", authors=[("Schafer","J."),("Strimmer","K.")], year=2005,
     title="A shrinkage approach to large-scale covariance matrix estimation and "
           "implications for functional genomics",
     container="Stat. Appl. Genet. Mol. Biol.", volume="4", pages=None,
     doi="10.2202/1544-6115.1175", kind="article", old=None, tier="O",
     note="Crossref record carries NO page or article number. Do not quote a page."),

# ============================================================================
# 2e. Rank deficiency, referencing, artifacts
# ============================================================================
dict(key="sabbagh2020", authors=[("Sabbagh","D."),("Ablin","P."),("Varoquaux","G."),
     ("Gramfort","A."),("Engemann","D.A.")], year=2020,
     title="Predictive regression modeling with MEG/EEG: from source power to signals and "
           "cognitive states",
     container="NeuroImage", volume="222", pages="116893",
     doi="10.1016/j.neuroimage.2020.116893", kind="article", old=None, tier="E",
     note="STRONGEST citation for the average-reference point. Treats rank-deficient "
          "covariance on the SPD manifold explicitly."),

dict(key="mcfarland1997", authors=[("McFarland","D.J."),("McCane","L.M."),("David","S.V."),
     ("Wolpaw","J.R.")], year=1997,
     title="Spatial filter selection for EEG-based communication",
     container="Electroencephalogr. Clin. Neurophysiol.", volume="103", pages="386-394",
     doi="10.1016/S0013-4694(97)00022-2", kind="article", old=None, tier="E",
     note="Direct empirical evidence that the reference montage changes SMR classification. "
          "The primary-source backing for 'the diagnosis partly measures your preprocessing'."),

dict(key="schlogl2007eog", authors=[("Schlogl","A."),("Keinrath","C."),("Zimmermann","D."),
     ("Scherer","R."),("Leeb","R."),("Pfurtscheller","G.")], year=2007,
     title="A fully automated correction method of EOG artifacts in EEG recordings",
     container="Clin. Neurophysiol.", volume="118", pages="98-104",
     doi="10.1016/j.clinph.2006.09.003", kind="article", old=None, tier="E",
     note="The exact EOG regression method behind variant C, from the same Graz group as "
          "Dataset 2a."),

dict(key="zanini2018", authors=[("Zanini","P."),("Congedo","M."),("Jutten","C."),("Said","S."),
     ("Berthoumieu","Y.")], year=2018,
     title="Transfer learning: a Riemannian geometry framework with applications to "
           "brain-computer interfaces",
     container="IEEE Trans. Biomed. Eng.", volume="65", pages="1107-1116",
     doi="10.1109/TBME.2017.2742541", kind="article", old=None, tier="E",
     note="Affine recentering: the canonical demonstration that affine invariance is a "
          "usable property, not just a theorem."),

dict(key="rodrigues2019", authors=[("Rodrigues","P.L.C."),("Jutten","C."),("Congedo","M.")],
     year=2019,
     title="Riemannian Procrustes analysis: transfer learning for brain-computer interfaces",
     container="IEEE Trans. Biomed. Eng.", volume="66", pages="2390-2401",
     doi="10.1109/TBME.2018.2889705", kind="article", old=None, tier="O"),

dict(key="rodrigues2021", authors=[("Rodrigues","P.L.C."),("Congedo","M."),("Jutten","C.")],
     year=2021,
     title="Dimensionality transcending: a method for merging BCI datasets with different "
           "dimensionalities",
     container="IEEE Trans. Biomed. Eng.", volume="68", pages="673-684",
     doi="10.1109/TBME.2020.3010854", kind="article", old=None, tier="O",
     note="DIRECTLY RELEVANT if the second dataset has a different channel count."),

dict(key="congedo2017dr", authors=[("Congedo","M."),("Rodrigues","P.L.C."),("Bouchard","F."),
     ("Barachant","A."),("Jutten","C.")], year=2017,
     title="A closed-form unsupervised geometry-aware dimensionality reduction method in the "
           "Riemannian manifold of SPD matrices",
     container="Proc. 39th Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC)",
     volume=None, pages="3198-3201",
     doi="10.1109/EMBC.2017.8037537", kind="inproceedings", old=None, tier="O"),

# ============================================================================
# 2f. Evaluation and statistics
# ============================================================================
dict(key="cohen1960", authors=[("Cohen","J.")], year=1960,
     title="A coefficient of agreement for nominal scales",
     container="Educ. Psychol. Meas.", volume="20", pages="37-46",
     doi="10.1177/001316446002000104", kind="article", old=None, tier="E"),

dict(key="schlogl2007eval", authors=[("Schlogl","A."),("Kronegg","J."),("Huggins","J.E."),
     ("Mason","S.G.")], year=2007,
     title="Evaluation criteria for BCI research",
     container="Toward Brain-Computer Interfacing", volume=None, pages="327-342",
     publisher="MIT Press, Cambridge, MA",
     doi="10.7551/mitpress/7493.003.0024", kind="chapter", old=None, tier="E",
     note="The BCI-specific justification for kappa over accuracy in multi-class MI."),

dict(key="combrisson2015", authors=[("Combrisson","E."),("Jerbi","K.")], year=2015,
     title="Exceeding chance level by chance: the caveat of theoretical chance levels in "
           "brain signal classification and statistical assessment of decoding accuracy",
     container="J. Neurosci. Methods", volume="250", pages="126-136",
     doi="10.1016/j.jneumeth.2015.01.010", kind="article", old=None, tier="E",
     note="Published in the TARGET JOURNAL. Why theoretical chance (25%) is not the right "
          "null at n = 288 trials."),

dict(key="nichols2001", authors=[("Nichols","T.E."),("Holmes","A.P.")], year=2001,
     title="Nonparametric permutation tests for functional neuroimaging: a primer with examples",
     container="Hum. Brain Mapp.", volume="15", pages="1-25",
     doi="10.1002/hbm.1058", kind="article", old=None, tier="E"),

dict(key="maris2007", authors=[("Maris","E."),("Oostenveld","R.")], year=2007,
     title="Nonparametric statistical testing of EEG- and MEG-data",
     container="J. Neurosci. Methods", volume="164", pages="177-190",
     doi="10.1016/j.jneumeth.2007.03.024", kind="article", old=None, tier="E",
     note="Published in the TARGET JOURNAL."),

# ============================================================================
# 3a. The deep-learning objection
# ============================================================================
dict(key="chevallier2024", authors=[("Chevallier","S."),("Carrara","I."),("Aristimunha","B."),
     ("Guetschel","P."),("Sedlar","S."),("Lopes","B."),("Velut","S."),("Khazem","S."),
     ("Moreau","T.")], year=2024,
     title="The largest EEG-based BCI reproducibility study for open science: the MOABB "
           "benchmark",
     container="arXiv:2404.15319", volume=None, pages=None,
     doi="10.48550/arXiv.2404.15319", kind="preprint", old=None, tier="E",
     note="THE DIRECT ANSWER to 'why no deep learning'. 30 pipelines, 36 datasets: "
          "'Riemannian approaches utilizing spatial covariance matrices exhibit superior "
          "performance, underscoring the necessity for significant data volumes to achieve "
          "competitive outcomes with deep learning techniques.' PREPRINT ONLY as of "
          "2026-07-29. RE-CHECK for a journal version before submission."),

dict(key="schirrmeister2017", authors=[("Schirrmeister","R.T."),("Springenberg","J.T."),
     ("Fiederer","L.D.J."),("Glasstetter","M."),("Eggensperger","K."),("Tangermann","M."),
     ("Hutter","F."),("Burgard","W."),("Ball","T.")], year=2017,
     title="Deep learning with convolutional neural networks for EEG decoding and visualization",
     container="Hum. Brain Mapp.", volume="38", pages="5391-5420",
     doi="10.1002/hbm.23730", kind="article", old=None, tier="E"),

dict(key="lawhern2018", authors=[("Lawhern","V.J."),("Solon","A.J."),("Waytowich","N.R."),
     ("Gordon","S.M."),("Hung","C.P."),("Lance","B.J.")], year=2018,
     title="EEGNet: a compact convolutional neural network for EEG-based brain-computer "
           "interfaces",
     container="J. Neural Eng.", volume="15", pages="056013",
     doi="10.1088/1741-2552/aace8c", kind="article", old=None, tier="E"),

dict(key="sakhavi2018", authors=[("Sakhavi","S."),("Guan","C."),("Yan","S.")], year=2018,
     title="Learning temporal information for brain-computer interface using convolutional "
           "neural networks",
     container="IEEE Trans. Neural Netw. Learn. Syst.", volume="29", pages="5619-5629",
     doi="10.1109/TNNLS.2018.2789927", kind="article", old=None, tier="E",
     note="CNN on Dataset 2a from the FBCSP group itself."),

dict(key="song2023", authors=[("Song","Y."),("Zheng","Q."),("Liu","B."),("Gao","X.")], year=2023,
     title="EEG Conformer: convolutional transformer for EEG decoding and visualization",
     container="IEEE Trans. Neural Syst. Rehabil. Eng.", volume="31", pages="710-719",
     doi="10.1109/TNSRE.2022.3230250", kind="article", old=None, tier="E"),

dict(key="lotte2018review", authors=[("Lotte","F."),("Bougrain","L."),("Cichocki","A."),
     ("Clerc","M."),("Congedo","M."),("Rakotomamonjy","A."),("Yger","F.")], year=2018,
     title="A review of classification algorithms for EEG-based brain-computer interfaces: "
           "a 10 year update",
     container="J. Neural Eng.", volume="15", pages="031005",
     doi="10.1088/1741-2552/aab2f2", kind="article", old=None, tier="O"),

dict(key="ingolfsson2020", authors=[("Ingolfsson","T.M."),("Hersche","M."),("Wang","X."),
     ("Kobayashi","N."),("Cavigelli","L."),("Benini","L.")], year=2020,
     title="EEG-TCNet: an accurate temporal convolutional network for embedded "
           "motor-imagery brain-machine interfaces",
     container="Proc. IEEE Int. Conf. Syst. Man Cybern. (SMC)", volume=None, pages="2958-2965",
     doi="10.1109/SMC42975.2020.9283028", kind="inproceedings", old=None, tier="O"),

dict(key="suzuki2026", authors=[("Suzuki","S."),("Nagashima","S."),("Sugiura","K.")], year=2026,
     title="Cortical-SSM: a deep state space model for motor imagery decoding from EEG signals",
     container="J. Neural Eng.", volume="23", pages="046032",
     doi="10.1088/1741-2552/ae89e8", kind="article", old=None, tier="O"),

# ============================================================================
# 3b. Limitations to pre-empt
# ============================================================================
dict(key="yamamoto2024", authors=[("Yamamoto","M.S."),("Sadatnejad","K."),("Tanaka","T."),
     ("Islam","M.R."),("Dehais","F."),("Tanaka","Y."),("Lotte","F.")], year=2024,
     title="Modeling complex EEG data distribution on the Riemannian manifold toward outlier "
           "detection and multimodal classification",
     container="IEEE Trans. Biomed. Eng.", volume="71", pages="377-387",
     doi="10.1109/TBME.2023.3295769", kind="article", old=None, tier="E",
     note="PRE-EMPTS A REAL ATTACK: our index assumes ONE Frechet mean per class, i.e. a "
          "unimodal per-class distribution. This paper argues EEG covariance distributions "
          "are often multimodal. Address in Limitations."),

dict(key="carrara2024pseudo", authors=[("Carrara","I."),("Papadopoulo","T.")], year=2024,
     title="Pseudo-online framework for BCI evaluation: a MOABB perspective using various MI "
           "and SSVEP datasets",
     container="J. Neural Eng.", volume="21", pages="016003",
     doi="10.1088/1741-2552/ad171a", kind="article", old=None, tier="O",
     note="Offline-evaluation bias. Scopes our offline-only claim honestly."),

dict(key="carrara2024aug", authors=[("Carrara","I."),("Papadopoulo","T.")], year=2024,
     title="Classification of BCI-EEG based on the augmented covariance matrix",
     container="IEEE Trans. Biomed. Eng.", volume="71", pages="2651-2662",
     doi="10.1109/TBME.2024.3386219", kind="article", old=None, tier="O"),

dict(key="andreev2025", authors=[("Andreev","A."),("Cattan","G."),("Congedo","M.")], year=2025,
     title="The Riemannian means field classifier for EEG-based brain-computer interface data",
     container="Sensors", volume="25", pages="2305",
     doi="10.3390/s25072305", kind="article", old=None, tier="O",
     note="Cite when noting MDM is a control, not a tuned decoder."),

# ============================================================================
# 3c. Nonstationarity (Phase 3g)
# ============================================================================
dict(key="shenoy2006", authors=[("Shenoy","P."),("Krauledat","M."),("Blankertz","B."),
     ("Rao","R.P.N."),("Muller","K.-R.")], year=2006,
     title="Towards adaptive classification for BCI",
     container="J. Neural Eng.", volume="3", pages="R13-R23",
     doi="10.1088/1741-2560/3/1/R02", kind="article", old=None, tier="E",
     note="AUTHOR LIST IS Shenoy, Krauledat, Blankertz, Rao, Muller -- not Krusienski or "
          "Wolpaw. This is a commonly miscited paper."),

dict(key="saha2020", authors=[("Saha","S."),("Baumert","M.")], year=2020,
     title="Intra- and inter-subject variability in EEG-based sensorimotor brain computer "
           "interface: a review",
     container="Front. Comput. Neurosci.", volume="13", pages="87",
     doi="10.3389/fncom.2019.00087", kind="article", old=None, tier="E",
     note="Note the volume/article are 2019 numbering though the record is dated 2020."),

dict(key="li2010", authors=[("Li","Y."),("Kambara","H."),("Koike","Y."),("Sugiyama","M.")],
     year=2010,
     title="Application of covariate shift adaptation techniques in brain-computer interfaces",
     container="IEEE Trans. Biomed. Eng.", volume="57", pages="1318-1324",
     doi="10.1109/TBME.2009.2039997", kind="article", old=None, tier="E"),

dict(key="krauledat2008", authors=[("Krauledat","M."),("Tangermann","M."),("Blankertz","B."),
     ("Muller","K.-R.")], year=2008,
     title="Towards zero training for brain-computer interfacing",
     container="PLoS ONE", volume="3", pages="e2967",
     doi="10.1371/journal.pone.0002967", kind="article", old=None, tier="O"),

# ============================================================================
# 4. Second-dataset support (only needed if the multi-dataset extension happens)
# ============================================================================
dict(key="kwon2020", authors=[("Kwon","O.-Y."),("Lee","M.-H."),("Guan","C."),("Lee","S.-W.")],
     year=2020,
     title="Subject-independent brain-computer interfaces based on deep convolutional neural "
           "networks",
     container="IEEE Trans. Neural Netw. Learn. Syst.", volume="31", pages="3839-3852",
     doi="10.1109/TNNLS.2019.2946869", kind="article", old=None, tier="O",
     note="BASELINE CHECK for Lee2019_MI: subject-dependent Table II gives CSP 68.57+-17.57, "
          "FBCSP 70.59+-18.56, i.e. a published mean FBCSP-minus-CSP of about +2.0 points -- "
          "the exact quantity our permutation test operates on. WITHIN-session, not cross."),

dict(key="faller2012", authors=[("Faller","J."),("Vidaurre","C."),("Solis-Escalante","T."),
     ("Neuper","C."),("Scherer","R.")], year=2012,
     title="Autocalibration and recurrent adaptation: towards a plug and play online ERD-BCI",
     container="IEEE Trans. Neural Syst. Rehabil. Eng.", volume="20", pages="313-319",
     doi="10.1109/TNSRE.2012.2189584", kind="article", old=None, tier="O",
     note="The dataset paper for BNCI2015_001, the recommended low-risk second dataset."),

dict(key="leejh2020", authors=[("Lee","M.-H."),("Yoon","J.-G."),("Lee","S.-W.")], year=2020,
     title="Predicting motor imagery performance from resting-state EEG using dynamic causal "
           "modeling",
     container="Front. Hum. Neurosci.", volume="14", pages="321",
     doi="10.3389/fnhum.2020.00321", kind="article", old=None, tier="O",
     note="Same Lee2019 dataset. A pre-task predictor correlates with MI accuracy at r = .54 "
          "(session 1) and r = .42 (session 2). Directly comparable in kind to Blankertz "
          "2010's r = .53 and to our r = .89."),

# ============================================================================
# 5. WATCH ONLY -- do not cite yet, re-check before submission
# ============================================================================
dict(key="kojima2026", authors=[("Kojima","S."),("Lotte","F.")], year=2026,
     title="Quantifying event-related (de)synchronization variability for brain-computer "
           "interface: a unified and interpretable framework",
     container="arXiv:2607.21119", volume=None, pages=None,
     doi="10.48550/arXiv.2607.21119", kind="preprint", old=None, tier="E",
     note="READ IN FULL 2026-08-01 (incl. supplementary tables); promoted W -> E, cleared "
          "to cite. Posted 2026-07-23, two days before our JNE submission. Nine variability "
          "metrics = dispersion of ERD/S features about a centroid, over three modalities "
          "(temporal/spatial/frequential) x three levels (within-trial/between-trial/"
          "between-trial-group). N = 133 = Dreyer2023 (87 - 5 excluded) + LEE2019 (54 - 3). "
          "THEY USE ONE OF OUR COHORTS and exclude subjects 12, 34 and 47 for excessive "
          "noise -- S12 is one of our three FBCSP recoveries, so the exclusion must be "
          "addressed in our text before a reviewer finds it. THE USEFUL RESULT: on Lee2019, "
          "within-user, every pure-variability metric tops out at |R| = 0.41, while "
          "MITT_InterTrialVar reaches -0.64, and they explain it themselves (Sec. V-A) as "
          "'within-class variance normalized by the total variance... this total variance "
          "also reflects the between-class variance, i.e. class separability'. That is "
          "independent support for our index INCLUDING a between-class term. Do NOT compare "
          "-0.64 with our .58: theirs is Spearman against WITHIN-user accuracy (TSLR, 40/10 "
          "split inside one session), ours is Pearson against CROSS-session kappa. They use "
          "Spearman + Benjamini-Hochberg over metrics; we use Pearson + Bonferroni over "
          "subjects. Lotte is a suggested reviewer and the origin of our index. Full "
          "comparison in materials_to_write/18_kojima_lotte_check.md."),

dict(key="hajhassani2026", authors=[("Hajhassani","D."),("Aristimunha","B."),
                                    ("Graignic","P.-A."),("Mellot","A."),("Kusch","L."),
                                    ("Delorme","A."),("Semah","T."),("Caillet","A.H.")],
     year=2026,
     title="From EEG cleaning to decoding: the role of artifact rejection in MI-based BCIs",
     container="arXiv:2605.12408", volume=None, pages=None,
     doi="10.48550/arXiv.2605.12408", kind="preprint", old=None, tier="W",
     note="13 MI datasets: artifact-rejection effects are 'strongly subject- and "
          "regime-dependent'. Independent support for the S6 flip under variant C. "
          "AUTHOR LIST COMPLETED 2026-08-02 (eight authors), from the Semantic Scholar "
          "record for arXiv:2605.12408 and the arXiv HTML rendering of v1, which agree "
          "exactly. No version of record as of 2026-08-02 (Crossref, PubMed, OpenAlex, "
          "Semantic Scholar all show preprint only)."),

dict(key="kang2026", authors=[("Kang","T."),("Chen","Y."),("Wallraven","C.")], year=2024,
     title="I see artifacts: ICA-based EEG artifact removal does not improve deep network "
           "decoding across three BCI tasks",
     container="J. Neural Eng.", volume="21", pages="066036",
     doi="10.1088/1741-2552/ad788e", kind="article", old=None, tier="W",
     note="VERSION OF RECORD FOUND 2026-08-02. Was filed here as a 2026 preprint "
          "(arXiv:2605.06018); it is in fact J. Neural Eng. 21(6), 066036, published "
          "2024-12-20, PMID 39250958, DOI 10.1088/1741-2552/ad788e. Confirmed by four "
          "independent routes: IOPscience, Crossref DOI lookup, Semantic Scholar "
          "(externalIds on the arXiv record carry this DOI and PMID), and PubMed. "
          "ODDITY WORTH KNOWING: the arXiv id 2605.06018 is a May-2026 posting, ~18 "
          "months AFTER journal publication -- a late author deposit, not a preprint. "
          "That is why a preprint-shaped entry looked correct for so long. THE KEY IS "
          "STILL kang2026 because keys are stable identifiers here; the in-text label "
          "is now (Kang et al., 2024). Counterweight to hajhassani2026 -- cite both or "
          "neither, so the artifact claim stays balanced."),
]


# ---------------------------------------------------------------------------
# Sanity checks that run on import. A silent duplicate key would corrupt every
# downstream citation, so this is not optional.
# ---------------------------------------------------------------------------
def _selfcheck():
    keys = [r["key"] for r in REFS]
    dupes = {k for k in keys if keys.count(k) > 1}
    if dupes:
        raise ValueError(f"duplicate keys in REFS: {sorted(dupes)}")

    required = {"key", "authors", "year", "title", "kind", "tier"}
    for r in REFS:
        missing = required - set(r)
        if missing:
            raise ValueError(f"{r.get('key','<no key>')}: missing fields {sorted(missing)}")
        if not r["authors"]:
            raise ValueError(f"{r['key']}: empty author list")
        if r["tier"] not in {"E", "O", "W"}:
            raise ValueError(f"{r['key']}: bad tier {r['tier']!r}")
        if r.get("doi") is None and r["key"] not in NO_DOI_REASON:
            raise ValueError(
                f"{r['key']}: doi is None but there is no entry in NO_DOI_REASON "
                f"explaining why. A missing DOI must be a documented decision, not an "
                f"oversight."
            )

    olds = [r["old"] for r in REFS if r.get("old") is not None]
    dup_old = {n for n in olds if olds.count(n) > 1}
    if dup_old:
        raise ValueError(f"two entries claim the same legacy [n]: {sorted(dup_old)}")

    return True


_selfcheck()

BY_KEY = {r["key"]: r for r in REFS}
BY_OLD = {r["old"]: r for r in REFS if r.get("old") is not None}
