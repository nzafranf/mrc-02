# 19 results (written by run.py evaluate)

Population: questions with a non-empty Gemma answer. Score / EM / F1. 10000 passage-clustered resamples.

val_tune: S 74.23; R(θ): 0.0: 73.07, 0.3: 73.07, 0.5: 73.21, 0.7: 73.47, 0.9: 74.17 → **θ = 0.9**

## val_report

| part | n | raw Gemma | S (#4) | R(θ) | R − S [95% CI] | p | changed | wins / losses | R(θ)+rules |
|---|---|---|---|---|---|---|---|---|---|
| all | 635 | 70.12 / 60.47 / 79.77 | 77.56 / 71.81 / 83.32 | 77.34 / 71.18 / 83.50 | -0.22 [-1.29, 0.86] | 0.6912 | 50 | 18 / 21 | 77.27 |
| idk | 600 | 70.36 / 61.00 / 79.71 | 77.30 / 71.67 / 82.93 | 77.44 / 71.50 / 83.37 | +0.14 [-0.90, 1.22] | 0.7962 | 46 | 18 / 17 | 77.27 |
| new | 35 | 66.10 / 51.43 / 80.78 | 82.11 / 74.29 / 89.94 | 75.68 / 65.71 / 85.64 | -6.44 [-14.66, -0.23] | 0.0238 | 4 | 0 / 4 | 77.39 |
| C does not fire | 509 | 76.68 / 71.12 / 82.24 | 77.24 / 71.91 / 82.58 | 77.51 / 72.30 / 82.72 | +0.27 [-0.37, 0.95] | 0.4186 | 14 | 5 / 3 | 77.42 |

Examples (raw → S → R | gold):

- 'portable Handie-talkie SCR536' → 'SCR536' → **'portable Handie-talkie SCR536'** | 'portable Handie-talkie SCR536'
- 'suatu bidang yang meneliti peran logam dalam biologi' → 'bidang yang meneliti peran logam dalam biologi' → **'suatu bidang yang meneliti peran logam dalam biologi'** | 'bidang yang meneliti peran logam dalam biologi'
- 'gereja-gereja Afrika-Amerika' → 'Afrika-Amerika' → **'gereja-gereja Afrika-Amerika'** | 'gereja-gereja Afrika-Amerika'
- 'seorang imam misionaris di daerah misi yang ditunjuk Paus untuk memimpin suatu Prefektur Apostolik' → 'imam misionaris di daerah misi yang ditunjuk Paus untuk memimpin suatu Prefektur Apostolik' → **'seorang imam misionaris di daerah misi yang ditunjuk Paus untuk memimpin suatu Prefektur Apostolik'** | 'seorang imam misionaris di daerah misi yang ditunjuk Paus untuk memimpin suatu Prefektur Apostolik'
- 'sebuah bagian dari Mahabharata yang termasyhur, dalam bentuk dialog yang dituangkan dalam bentuk syair' → 'bagian dari Mahabharata yang termasyhur, dalam bentuk dialog yang dituangkan dalam bentuk syair' → **'sebuah bagian dari Mahabharata yang termasyhur, dalam bentuk dialog yang dituangkan dalam bentuk syair'** | 'bagian dari Mahabharata yang termasyhur, dalam bentuk dialog yang dituangkan dalam bentuk syair'
- 'tempat suci Zeus di Olympia, Yunani' → 'Olympia, Yunani' → **'tempat suci Zeus di Olympia, Yunani'** | 'tempat suci Zeus di Olympia'
- 'suatu bidang penelitian ilmiah yang sering digunakan dalam ilmu sosial, terutama dalam antropologi dan beberapa cabang sosiologi' → 'bidang penelitian ilmiah yang sering digunakan dalam ilmu sosial, terutama dalam antropologi dan beberapa cabang sosiologi' → **'suatu bidang penelitian ilmiah yang sering digunakan dalam ilmu sosial, terutama dalam antropologi dan beberapa cabang sosiologi'** | 'bidang penelitian ilmiah yang sering digunakan dalam ilmu sosial, terutama dalam antropologi dan beberapa cabang sosiologi'
- 'Hari Raya Trisuci Waisak' → 'Trisuci Waisak' → **'Hari Raya Trisuci Waisak'** | 'Trisuci Waisak'
- 'sebuah rumah mantan budak istananya' → 'rumah mantan budak istananya' → **'sebuah rumah mantan budak istananya'** | 'rumah mantan budak istananya'
- 'pertengahan Juni 1945' → 'Juni 1945' → **'pertengahan Juni 1945'** | 'pertengahan Juni 1945'
- 'Robert Downey Jr.' → 'Robert Downey Jr.' → **'Robert Downey Jr'** | 'Robert Downey Jr'
- 'tahun 2010' → '2010,' → **'2010'** | '2010'
- 'Sultan Hamengkubuwana I dari permaisuri Gusti Kangjeng Ratu Hageng' → 'Sultan Hamengkubuwana I dari permaisuri Gusti Kangjeng Ratu Hageng' → **'Gusti Kangjeng Ratu Hageng'** | 'Sultan Hamengkubuwana I dari permaisuri Gusti Kangjeng Ratu Hageng'
- 'suatu alat yang dapat mengubah suatu bentuk energi ke bentuk energi lainnya' → 'alat yang dapat mengubah suatu bentuk energi ke bentuk energi lainnya' → **'suatu alat yang dapat mengubah suatu bentuk energi ke bentuk energi lainnya'** | 'alat yang dapat mengubah suatu bentuk energi ke bentuk energi lainnya'
- 'dulunya dipakai untuk nama bulan pertama dalam setahun, tapi sekarang hanya digunakan untuk menyebut tiga hari pertama pada awal tahun' → 'nama bulan pertama dalam setahun' → **'dulunya dipakai untuk nama bulan pertama dalam setahun, tapi sekarang hanya digunakan untuk menyebut tiga hari pertama pada awal tahun'** | 'Tahun baru'

## shift_dev_tune

| part | n | raw Gemma | S (#4) | R(θ) | R − S [95% CI] | p | changed | wins / losses | R(θ)+rules |
|---|---|---|---|---|---|---|---|---|---|
| all | 90 | 85.84 / 78.89 / 92.78 | 85.00 / 77.78 / 92.23 | 85.74 / 78.89 / 92.60 | +0.74 [0.00, 2.30] | 0.7072 | 2 | 1 / 0 | 85.74 |
| new | 90 | 85.84 / 78.89 / 92.78 | 85.00 / 77.78 / 92.23 | 85.74 / 78.89 / 92.60 | +0.74 [0.00, 2.30] | 0.7100 | 2 | 1 / 0 | 85.74 |
| C does not fire | 83 | 86.89 / 80.72 / 93.06 | 87.69 / 81.93 / 93.46 | 87.69 / 81.93 / 93.46 | +0.00 [0.00, 0.00] | 2.0000 | 0 | 0 / 0 | 87.69 |

## shift_dev_report

| part | n | raw Gemma | S (#4) | R(θ) | R − S [95% CI] | p | changed | wins / losses | R(θ)+rules |
|---|---|---|---|---|---|---|---|---|---|
| all | 84 | 83.33 / 73.81 / 92.85 | 83.89 / 75.00 / 92.77 | 83.09 / 73.81 / 92.37 | -0.79 [-2.44, 0.00] | 0.7258 | 2 | 0 / 1 | 83.09 |
| new | 84 | 83.33 / 73.81 / 92.85 | 83.89 / 75.00 / 92.77 | 83.09 / 73.81 / 92.37 | -0.79 [-2.44, 0.00] | 0.7282 | 2 | 0 / 1 | 83.09 |
| C does not fire | 79 | 85.40 / 77.22 / 93.58 | 85.40 / 77.22 / 93.58 | 84.55 / 75.95 / 93.16 | -0.84 [-2.60, 0.00] | 0.7200 | 1 | 0 / 1 | 84.55 |

## Expectations (PREREG.md)

- G1 (R beats S on val_report IDK-MRC, CI above 0): failed (+0.14 [-0.90, 1.22], p 0.7962).
- G2 (val_report new segment, point estimate ≥ 0): failed (-6.44 [-14.66, -0.23]).
- G3 (where C does not fire, point estimate > 0): held (+0.27 [-0.37, 0.95]).
- Submission rule: no submission.
