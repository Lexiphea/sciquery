"""Realistic references-section snippets, one per marker style seen in the
real corpus, used by the reference-extraction regression tests.

Each snippet is a faithfully-shaped (lightly trimmed) excerpt of a real
bibliography: entries are collapsed onto a single run the way
``pymupdf_parser`` delivers a references section, so the splitters are
exercised exactly as they are in production.
"""

from __future__ import annotations

# Numbered ``[N]`` bibliography whose entry bodies carry bare volume/page
# numbers ("Vol. 51.", page ranges) that must not be mistaken for markers.
NUMERIC_BRACKET = (
    "[1] Saeid Balaneshin-kordan and Alexander Kotov. 2017. Embedding-based "
    "Query Expansion for Weighted Sequential Dependence Retrieval Model. In "
    "Proceedings of SIGIR. ACM, 1213-1216. "
    "[2] Lisa Ballesteros and Bruce Croft. 1996. Dictionary methods for "
    "cross-lingual information retrieval. In Proceedings of DEXA. Springer, "
    "791-801. "
    "[3] Victor Lavrenko and W Bruce Croft. 2017. Relevance-based language "
    "models. In SIGIR Forum, Vol. 51. ACM, 260-267. "
    "[4] George A Miller. 1995. WordNet: a lexical database for English. "
    "Commun. ACM 38, 11 (1995), 39-41."
)

# Numbered ``[N]`` bibliography, year-at-end style with CoRR/arXiv identifiers.
NUMERIC_BRACKET_YEAR_AT_END = (
    "[1] Tobias Achterberg. SCIP: solving constraint integer programs. "
    "Mathematical Programming Computation, 1(1):1-41, 2009. "
    "[2] Maria-Florina Balcan, Dan DeBlasio, Travis Dick, Carl Kingsford, "
    "Tuomas Sandholm, and Ellen Vitercik. How much data is sufficient to learn "
    "high-performing algorithms? arXiv preprint arXiv:1908.02894, 2019. "
    "[3] Evelyn Beale. Branch and bound methods for mathematical programming "
    "systems. Annals of Discrete Mathematics, 5:201-219, 1979."
)

# Bracketed author-year markers (``[Surname et al., YYYY]``), authors and year
# at the end of each entry.
BRACKET_AUTHOR_YEAR = (
    "[Alvarez-Socorro et al., 2015] AJ Alvarez-Socorro, GC Herrera-Almarza, "
    "and LA Gonzalez-Diaz. Eigencentrality based on dissimilarity measures "
    "reveals central nodes in complex networks. Scientific reports, 5:17095, "
    "2015. "
    "[Grover and Leskovec, 2016] Aditya Grover and Jure Leskovec. node2vec: "
    "Scalable feature learning for networks. In KDD, pages 855-864. ACM, 2016. "
    "[Kipf and Welling, 2017] Thomas N. Kipf and Max Welling. Semi-supervised "
    "classification with graph convolutional networks. In ICLR, 2017."
)

# Bare bracketed-year markers (AAAI ``[YYYY]``), authors after the marker,
# publication year repeated as its own sentence.
BRACKET_BARE_YEAR = (
    "[2013] Barthelemy, J., and Toint, P. L. 2013. Synthetic population "
    "generation without a sample. Transportation Science 47(2):266-279. "
    "[1996] Beckman, R. J.; Baggerly, K. A.; and McKay, M. D. 1996. Creating "
    "synthetic baseline populations. Transportation Research Part A 30(6):415-429. "
    "[2007] Nelsen, R. B. 2007. An introduction to copulas. Springer."
)

# Unmarked hanging-indent, author-year-first (ACL/ARR): ``Authors. YEAR.
# Title. Venue.``
HANGING_AUTHOR_YEAR_FIRST = (
    "Daniel Adiwardana, Minh-Thang Luong, David R So, and Noah Fiedel. 2020. "
    "Towards a human-like open-domain chatbot. arXiv preprint arXiv:2001.09977. "
    "Jason Baumgartner, Savvas Zannettou, Brian Keegan, Megan Squire, and "
    "Jeremy Blackburn. 2020. The pushshift reddit dataset. In Proceedings of "
    "the International AAAI Conference on Web and Social Media, volume 14, pages "
    "830-839. "
    "Samuel R. Bowman, Gabor Angeli, Christopher Potts, and Christopher D. "
    "Manning. 2015. A large annotated corpus for learning natural language "
    "inference. In Proceedings of EMNLP, pages 632-642."
)

# Unmarked hanging-indent, surname-first with trailing initials, year-at-end
# (ICML/JMLR): ``Surname, I., ... Title. Venue, YEAR.``
HANGING_SURNAME_INITIALS = (
    "Bell, S., Upchurch, P., Snavely, N., and Bala, K. Material recognition in "
    "the wild with the materials in context database. CoRR, abs/1412.0623, 2014. "
    "Simonyan, K. and Zisserman, A. Two-stream convolutional networks for "
    "action recognition in videos. CoRR, abs/1406.2199, 2014. "
    "Szegedy, C., Liu, W., and Jia, Y. Going deeper with convolutions. CoRR, "
    "abs/1409.4842, 2014."
)

# Unmarked initials-first entries whose physical line boundaries carry the
# hanging-indent signal. The publication year/URL closes one entry and the next
# author list starts on a fresh line.
HANGING_INITIALS_FIRST_LINES = (
    "J. Achiam, S. Adler, S. Agarwal, et al. Gpt-4 technical report.\n"
    "arXiv preprint arXiv:2303.08774, 2023.\n"
    "R. Agarwal, N. Vieillard, Y. Zhou, and O. Bachem. On-policy distillation of\n"
    "language models: Learning from self-generated mistakes. In ICLR, 2024.\n"
    "J. Ainslie, J. Lee-Thorp, and M. de Jong. Gqa: Training generalized\n"
    "multi-query transformer models. arXiv preprint arXiv:2305.13245, 2023."
)

HANGING_APA = (
    "Allen, J. F., Schubert, L. K., and Traum, D. R. (1995). The TRAINS project: "
    "a case study in building a conversational planning agent. Journal of Experimental AI.\n\n"
    "Arle, J. E., and Carlson, K. W. (2021). Medical diagnosis and treatment is "
    "NP-complete. Journal of Experimental AI."
)

# Springer/LNCS numbered with a colon terminating the author list.
NUMERIC_COLON_SPRINGER = (
    "1. Achiam, J., Adler, S., Agarwal, S., et al.: Gpt-4 technical report. "
    "arXiv preprint arXiv:2303.08774 (2023) "
    "2. An, S., Xu, L., Deng, Z., Zhang, H.: Hfm: A hybrid fusion method for "
    "underwater image enhancement. Engineering applications of artificial "
    "intelligence 127, 107219 (2024)"
)

# Elsevier initials-first, comma-delimited (``I. Surname, ..., Title, in:
# Venue, YEAR``).
ELSEVIER_COMMA = (
    "[1] T. Lin, W. Tian, Q. Mei, C. Hong, The dual-sparse topic model: mining "
    "focused topics and focused terms in short text, in: International "
    "Conference on World Wide Web, 2014. "
    "[2] X. Cheng, X. Yan, Y. Lan, J. Guo, Btm: Topic modeling over short texts, "
    "in: IEEE Transactions on Knowledge and Data Engineering, 2014, pp. 928-940."
)

# Comma-delimited references where the author block uses ``and`` or contains
# only one author, rather than the repeated comma form handled by Elsevier.
COMMA_TITLE_FALLBACK = (
    "[1] S. Fuller and M. FAHIMA, Importance of ICD-10, AHIMA, (2009) "
    "[2] S. Nadathur, Maximizing the value of hospital administrative datasets, "
    "AHR, (2010), 34(2), 216-223 "
    "[3] S., Oramas, O., Nieto, M., Sordo, M. and X. Serra, A deep multimodal "
    "approach for cold-start music recommendation, RecSys, (2017), 32-37"
)

# IEEE quoted-title (``I. Surname et al., "Title," in Proc. Venue, YEAR``).
IEEE_QUOTED = (
    '[1] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-'
    'Intensive NLP Tasks," in Proc. NeurIPS, 2020. '
    '[2] Y. Malkov and D. Yashunin, "Efficient and Robust Approximate Nearest '
    'Neighbor Search Using Hierarchical Navigable Small World Graphs," IEEE '
    "Trans. PAMI, vol. 42, no. 4, pp. 824-836, 2020."
)

# Appendix proof text with sequential-looking numbers that must NOT be parsed
# as a bibliography.
APPENDIX_PROOF = (
    "1. First consider Eq. (2) with coefficient 3.14. Case 3. The claim follows "
    "from the bound stated in 2024 dimensions. By 1. we may repeat the argument "
    "for Eq. (7). It follows that the statement holds for all n."
)
