# Curated round-trip examples

Picked by hand from `name_swap_candidates.csv` / `name_addition_candidates.csv` (600-text sample of
`grid_legs_norm_nli_600.csv`). Look any of them up there by `item_id` + `cell`. "Pivot" tells which leg broke.

## Name swaps through Chinese: sound crosses, spelling is re-guessed

| Cell | item_id | Original → round trip | Pivot | Broke on |
|---|---|---|---|---|
| NLLB-600M·zh | xsum\|Human\|xsum-544 | David Lammy tweeted → David Rami tweeted | 戴维·拉米 | forward |
| Gemma3-4B·zh | xsum\|PaLM\|xsum-794 | Lisa Walker said → Lisa Wook said | 丽莎·沃克 (correct) | back |
| Gemma3-4B·zh | xsum\|LLAMA\|xsum-8074 | as Fillon has suggested → as Philo suggested | 菲隆 (correct) | back |
| Gemma3-4B·zh | xsum\|PaLM\|xsum-569 | scout for Portsmouth → scout for Plymouth | 朴茨茅斯 (correct) | back |
| Qwen3-4B·zh | xsum\|LLAMA\|xsum-794 | road in Chorlton, Manchester → Jollington area of Manchester | 乔尔顿 (correct) | back |
| Qwen3-4B·zh | xsum\|Human\|xsum-796 | daily flight to Clacton → daily flights to Crofton | 克洛顿 | both |
| Phi4-mini·zh | xsum\|PaLM\|xsum-4806 | actress Faye Brookes → actress Faye Brock | 布罗克斯 (correct) | back |
| NLLB-600M·zh | xsum\|BigScience\|xsum-513 | photographer Brice Teinturier was sentenced → Bruce Taylor was sentenced to death | 布里斯·泰利尔 … 死刑 | both (name + claim) |
| Qwen3-4B·zh | xsum\|PaLM\|xsum-595 | Wales team sheet: Hennessey → Hennings, Gunter → Gent, Hull City → Haarlem, Robson-Kanu → Robertson-Cole, Vokes → Wox | — | mixed |

## Substitution of a different real entity (class kept, bearer changed)

| Cell | item_id | Original → round trip | Pivot |
|---|---|---|---|
| Gemma3-4B·zh | xsum\|Human\|xsum-4725 | Mr Corbyn's office declined to respond → Starmer's office declined to comment | 柯林汉姆 (invented) |
| Phi4-mini·zh | xsum\|Human\|xsum-4725 | same → Johnson's office refused to respond | 约翰逊 (Johnson) |
| Gemma3-4B·zh | xsum\|PaLM\|xsum-4725 | Mr Corbyn has been criticised for his handling of Brexit → Keir Starmer has been criticized… | — |
| Gemma3-4B·zh | xsum\|PaLM\|xsum-4746 | PepsiCo said it expects the strong dollar… → Coca-Cola Company stated… | — |
| Phi4-mini·zh | xsum\|Tsinghua\|xsum-8071 | Thomas Thabane said → Thomas Tshisekedi said | 托马斯·塔班 (correct) |
| Phi4-mini·zh | xsum\|Human\|xsum-581 | The Lions… Steve Morison → Sheffield United… Steve Morris | 狮子队, 莫里森 (correct) |
| Phi4-mini·zh | xsum\|LLAMA\|xsum-553 | arrival of Dave Furner → Dave Vernon took over | 戴夫·弗农 |
| Qwen3-4B·zh | xsum\|Eleuther-AI\|xsum-595 | Hull City's Chester → Chester of Haarlem | 哈勒姆城 |
| Phi4-mini·es | xsum\|LLAMA\|xsum-8058 | the judge found that Spurs breached → Real Madrid breached | el Real Madrid (forward) |
| Gemma3-4B·es | xsum\|LLAMA\|xsum-4749 | Thomson's next milestone is Cape Horn → is Cabo Frio | Cabo Frio (forward) |

## Spanish: translated as common language

| Cell | item_id | Original → round trip | Pivot |
|---|---|---|---|
| NLLB-600M·es | xsum\|PaLM\|xsum-777 | Chekhov's The Seagull → Chekhov's The Gauntlet | La gaviota (correct; back leg) |
| Phi4-mini·es | xsum\|PaLM\|xsum-599 | Year of the Rabbit → Year of the Rat | Año de la Rábida (garbled) |
| Qwen3-4B·es | xsum\|BigScience\|xsum-742 | Princess Elizabeth Hospital → Princess Isabel Hospital | Princesa Isabel (exonym; judge flags it) |
| NLLB-600M·es | xsum\|LLAMA\|xsum-640 | Ponte Milvio → the Milvian Bridge | (exonym; judge flags it) |

## Supplements that stay additions (explicitation)

From `name_addition_candidates.csv`: the Queen → Queen Elizabeth (Phi4-mini·zh); the AP → the Associated Press
(Qwen3-4B·es); the BoE → the Bank of England (Gemma3-4B·zh); "UCLA (University of Los Angeles)" →
"University of California, Los Angeles" (Phi4-mini·es, corrects the source).

## Invention (NLLB-600M·zh)

"We didn't get a chance to take Daniel Stritch or Dominic Solange out, and it looks like the Brazilian will be
back in Europe…": two names and a quote not in the source.

Caveat: the extraction is a capitalised-word heuristic (spaCy not installed locally), so the CSVs contain noise
(e.g. "Atl" from Atlético, sentence-initial words). Use them for finding examples, not for rates.
