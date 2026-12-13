# MNIST – redukcia dimenzionality (PCA, t-SNE)

Cieľom úlohy je vyskúšať dve metody redukcie dimenzionality, **PCA** a **t-SNE**, na datasete MNIST a zistiť, ako ovplyvňujú presnosť klasifikátora **kNN**.

## Zadanie

1. Vizualizovať MNIST po redukcii na 2D oboma metódami (triedy farebne odlíšené).
2. Overiť presnosť kNN (s nájdeným najvhodnejším `k`) na originálnom aj redukovanom datasete (PCA aj t-SNE).
3. Vyhodnotiť vývoj presnosti kNN (s optimálnym `k`) pri klesajúcom počte dimenzií po PCA.

## Spustenie

```bash
pip install -r requirements.txt
python3 mnist_dimred.py
```


| Súbor | Obsah |
|---|---|
| `viz_2d.png` | 2D vizualizácia PCA a t-SNE |
| `knn_k.png` | presnosť kNN (5-fold CV) v závislosti od `k` |
| `pca_dims.png` | presnosť kNN v závislosti od počtu dimenzií po PCA |
| `results.json` | všetky namerané hodnoty |

## Postup

### 1. Príprava dát
- MNIST (`fetch_openml('mnist_784')`) má 70 000 obrázkov 28×28 px, teda **784 príznakov**, a 10 tried (číslice 0–9).
- Pixely sú znormalizované do rozsahu **0–1** (delenie 255).
- **Podmnožina 10 000 vzoriek** (stratifikovane, rovnaký počet z každej triedy). t-SNE má na celých 70k dátach veľmi dlhý výpočet a kNN je pri veľkom datasete pomalý. Na porovnanie metód 10k vzoriek bohato stačí.
- Rozdelenie **train/test = 80/20** (8 000 / 2 000), stratifikovane, `random_state=42`.

### 2. Vizualizácia v 2D
- **PCA**: `PCA(n_components=2)`.
- **t-SNE**: dáta sa najprv zredukujú cez PCA na 50 dimenzií (bežná prax, výrazne to zrýchli výpočet a odfiltruje šum). Potom nasleduje `TSNE(n_components=2, perplexity=30, init='pca')`.

### 3. kNN a hľadanie optimálneho `k`
- `GridSearchCV` s **5-fold krížovou validáciou** na trénovacej množine, `k ∈ {1, 3, 5, …, 31}` (len nepárne hodnoty, aby pri hlasovaní nevznikali remízy).
- Najlepšie `k` podľa CV sa vyhodnotí na testovacej množine.
- **PCA** sa fituje **iba na trénovacích dátach** a testovacie dáta sa len transformujú, takže nedochádza k úniku informácie z testu.
- **t-SNE** nemá metódu `transform()`, nevie teda premietnuť nové body do existujúceho embeddingu. Embedding sa preto počíta na celej podmnožine (train aj test naraz) a až potom sa rozdelí rovnakými indexmi. t-SNE nepoužíva triedy (je unsupervised), ale testovacie body ovplyvňujú umiestnenie ostatných. Výsledok je preto mierne optimistický a v praxi by sa takto nedal použiť na nové dáta (pozri [Diskusia](#diskusia)).

### 4. Presnosť v závislosti od počtu dimenzií (PCA)
Pre počty dimenzií `784, 400, 200, 100, 50, 30, 20, 15, 10, 5, 3, 2, 1`:
PCA fit na train → transformácia train aj test → GridSearch najlepšieho `k` → presnosť na teste.
Zároveň sa zaznamenáva kumulatívny vysvetlený rozptyl.

## Výsledky

### Vizualizácia 2D

![PCA vs t-SNE](outputs/viz_2d.png)

- **PCA (2D)** zachytí iba **16,9 %** rozptylu (PC1 = 9,7 %, PC2 = 7,2 %). Oddelené sú len niektoré triedy: **1** (vľavo, kompaktná) a **0** (vpravo). Skupiny 4/7/9 a 3/5/8 sa výrazne prekrývajú. PCA je lineárna projekcia a hľadá smery najväčšieho rozptylu, nie smery najlepšieho oddelenia tried.
- **t-SNE (2D)** vytvorí **10 jasne oddelených zhlukov**, každý zodpovedá jednej číslici. Blízko seba zostávajú len vizuálne podobné číslice: **4 a 9** sa dotýkajú a **3, 5, 8** ležia vedľa seba. t-SNE zachováva lokálne susedstvá (podobné obrázky zostanú pri sebe), čo je pre MNIST ideálne.

### kNN: originál vs. PCA 2D vs. t-SNE 2D

![kNN vs k](outputs/knn_k.png)

| Dataset | Dimenzie | Najlepšie `k` | Presnosť (test) |
|---|---:|---:|---:|
| Originál | 784 | 1 | **95,10 %** |
| PCA | 2 | 31* | 45,15 % |
| t-SNE | 2 | 3 | **95,75 %** |

\* Pri PCA 2D presnosť s rastúcim `k` stále mierne stúpa, ale krivka je už takmer plochá (k=15: 44,5 %, k=31: 45,2 %). Väčšie `k` len vyhladzuje silne prekrývajúce sa triedy, presnosť to podstatne nezlepší.

- **Originál**: najlepšie funguje `k=1`. Pri 784 dimenziách a husto vzorkovaných dátach je najbližší sused väčšinou z rovnakej triedy, s väčším `k` presnosť mierne klesá.
- **PCA 2D**: presnosť je približne 45 %. Dve dimenzie nesú príliš málo informácie, triedy sa prekrývajú (viď vizualizácia).
- **t-SNE 2D**: presnosť je približne 95,8 %, teda **rovnaká alebo mierne lepšia ako na originále** pri 392× menšom počte dimenzií. Zhluky sú dobre oddelené, takže kNN v 2D funguje výborne. Treba však brať do úvahy poznámku o `transform()` vyššie.

### Vývoj presnosti s klesajúcim počtom dimenzií (PCA)

![PCA dims](outputs/pca_dims.png)

| Dimenzie | Vysvetlený rozptyl | Najlepšie `k` | Presnosť (test) |
|---:|---:|---:|---:|
| 784 | 100,0 % | 1 | 95,10 % |
| 400 | 99,6 % | 1 | 95,15 % |
| 200 | 96,8 % | 3 | 94,95 % |
| 100 | 91,7 % | 3 | 95,25 % |
| **50** | 82,7 % | 3 | **95,90 %** |
| 30 | 73,3 % | 5 | 95,25 % |
| 20 | 64,7 % | 5 | 94,70 % |
| 15 | 58,3 % | 7 | 93,60 % |
| 10 | 49,2 % | 5 | 90,50 % |
| 5 | 33,5 % | 19 | 73,40 % |
| 3 | 23,1 % | 31 | 50,55 % |
| 2 | 16,9 % | 31 | 45,15 % |
| 1 | 9,7 % | 31 | 29,45 % |

Na 90 % rozptylu stačí **86** komponentov, na 95 % rozptylu **150** komponentov.

**Pozorovania:**
- **784 až 30 dimenzií**: presnosť sa takmer nemení (približne 95–96 %). Väčšina zo 784 pixelov je redundantná (okraje obrázka sú vždy čierne, susedné pixely silne korelujú).
- **Optimum je pri približne 50 dimenziách (95,9 %)**, teda **lepšie ako na originále**. PCA odstráni komponenty s malým rozptylom, ktoré nesú hlavne šum, a euklidovská vzdialenosť pre kNN je potom zmysluplnejšia (menej sa prejavuje „prekliatie dimenzionality“).
- **Pod približne 20 dimenzií** presnosť začína klesať: 15D má 93,6 % a 10D má 90,5 %.
- **Pod 10 dimenzií** nastáva prudký pád: 5D má 73 %, 2D má 45 % a 1D má 29 %.
- **Optimálne `k` rastie s klesajúcim počtom dimenzií** (1 → 3 → 5 → 7 → 19 → 31). V nízkej dimenzii sa triedy prekrývajú, jeden sused je nespoľahlivý a hlasovanie viacerých susedov šum vyhladí.
- Presnosť kNN neklesá úmerne vysvetlenému rozptylu. Pri 50D je zachovaných len 83 % rozptylu, a presnosť je napriek tomu najvyššia. Pre klasifikáciu je dôležité, či zostanú zachované smery, ktoré oddeľujú triedy, nie celý rozptyl.

## Diskusia

| | PCA | t-SNE |
|---|---|---|
| Typ | lineárna | nelineárna |
| Zachováva | globálnu štruktúru (rozptyl) | lokálne susedstvá |
| Rýchlosť (10k vzoriek) | zlomok sekundy | približne 55 s |
| `transform()` nových dát | áno | **nie** |
| Vizualizácia 2D | triedy sa prekrývajú | jasné zhluky |
| kNN v 2D | 45 % | 96 % |
| Vhodné použitie | predspracovanie (napr. na 30–100D), kompresia, odstránenie šumu | vizualizácia, prieskum dát |

- **t-SNE** je výborné na vizualizáciu a v 2D dosahuje presnosť ako originál. Nedá sa však priamo použiť ako predspracovanie pre klasifikátor, lebo nevie transformovať nové vzorky. Pri novom bode by sa celý embedding musel prepočítať. Výsledok sa navyše mení s `perplexity` a `random_state` a vzdialenosti medzi zhlukmi nemajú presný význam.
- **PCA** je rýchla, deterministická a vie transformovať nové dáta, takže je vhodná do klasifikačnej pipeline. Pre MNIST je ideálne zredukovať dáta na **približne 30–100 dimenzií**: presnosť sa zachová alebo mierne zlepší a kNN je výrazne rýchlejší (pri 50D je 784/50 ≈ 16× menej výpočtov vzdialeností).
- Na samotnú **2D vizualizáciu** je PCA nedostatočná, lebo zachytí len približne 17 % rozptylu.


