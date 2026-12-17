# CanineTraitMap

Live demo: https://canine-trait-map-cbvqhcfhjgx4wbwlykz9ad.streamlit.app/

## What this is
Military and civilian working dog supplies are bottlenecked by the fact that the best working dogs come at a tradeoff of shorter life expectancy. This is often 
caused by alleles that increase working-favored traits while also decreasing life expectancy by reducing longevity and orthopedic durability. This app scores both 
traits from a genotype matrix for each individual dog, finds the Pareto frontier for the best tradeoffs depending on the favored trait (workability or longevity), 
and simulates multiplex edits to showcase which direction each allele dosage change could benefit each dog.

## How it works (`src/pgs.py`)
- `filter_snps`: filters a DataFrame of GWAS weights associating single nucleotide polymorphisms (SNPs) to effects on longevity or workability for only the SNPs that
  have significant associations to a trait (p-values less than 0.05).
- `compute_pgs`: multiplies each individual dog's allele count of a SNP by that SNP's GWAS weight, adds all the results up to produce a raw score, then standardizes
   them into a z-score for relative comparability.
- `rank_candidates`: finds the dogs whose Workability/Longevity scores are Pareto-optimal—meaning no other dog in the cohort is at least as good on both traits and
  strictly better on at least one.
- `simulate_multiplex_edit`: changes an individual dog's allele count of a SNP and records the change in Workability/Longevity score by re-scoring it against the original
  cohort's mean and standard deviation. 

## Data note
This prototype is modeled on generated data of 50 individual dogs and 40 SNPs using real canine loci in the standard format of Darwin's Ark GCTA/PLINK.

<img width="1297" height="796" alt="image" src="https://github.com/user-attachments/assets/2b754e6a-3b90-412c-abc5-4051d73c37fb" />

## Run locally
```bash
git clone [https://github.com/Kcrisp4/canine-trait-map.git](https://github.com/Kcrisp4/canine-trait-map.git)
cd canine-trait-map
pip install -r requirements.txt
streamlit run app.py
