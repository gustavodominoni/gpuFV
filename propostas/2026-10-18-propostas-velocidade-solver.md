# Propostas de melhoria de velocidade do solver gpuFV

Análise feita em 2026-10-18 sobre o commit `39d5658` (branch `main`), em duas
etapas: primeiro só a partir do código-fonte (`core/`, `session/`, `apps/`,
`benchmarks/`, `tests/`, fixtures de `ui/tests/fixtures/`) e do histórico de
commits, sem ler `docs/` (a pedido do usuário); depois a documentação foi
lida e comparada com as propostas (**seção 0**). Nenhuma linha de código foi
alterada: este documento só contém propostas, para outro agente implementar.

> **Para o agente que vai implementar:** comece pela **seção 0**. Ela diz,
> para cada proposta, o que a documentação já mediu, testou ou descartou, e
> traz os números medidos por estágio que corrigem as estimativas das seções
> 1–4 (escritas antes da leitura dos docs). Onde as duas discordam, vale a
> seção 0.

---

## 0. Comparação com a documentação (`docs/`, lida depois da análise)

Arquivos lidos: `README.md`, `docs/plan.md`, `docs/status.md`,
`docs/phase7-plan.md`, `docs/phase8-plan.md`, `docs/plan-2026-10-09.md`,
`docs/baseline.md`, `docs/fma-contraction.md`; nas especificações das fases
5–6 (`phase5-*.md`, `phase6-beamweld-spec.md`) só as partes que tocam as
propostas.

### 0.1 Fatos da documentação que mudam a análise

1. **Orçamento medido** (`phase8-plan.md`, re-plan de 2026-10-13, tabela de
   10 passos, tolerâncias do caso, 1e-12): 111,4 ms de GPU por passo antes do
   padrão FP32 = 7 — p_rgh solve 31,7 (43,6 V-cycles/passo), alpha 31,7
   (MULES 12,0; preditor MULESCorr 9,1), térmico 20,3, p_rgh resto 16,4,
   momento 7,7, outros 3,7. Com FP32 = 7 (MULES ≈ 5) dá ≈ 104 ms, e as
   fusões do laço ε (item 3 da fase 8) tiraram mais 3,3 ms → **≈ 100 ms de
   GPU por passo** no caso base.
2. **Métrica certa = segundos de parede por ms simulado** (tolerâncias
   frouxas aumentam o número de passos): base 0,112 s/passo = 506 s/ms;
   `r05t9` (p_rgh relTol 0,05 e tolerância 1e-9) 392 s/ms (−22,5 %). Na
   janela de 3 ms (0,056 → 0,059), mais cara: base 551,6 s/ms, `r05t9`
   444,5 s/ms (−19,4 %). O log que usei na análise (≈ 85 ms/passo) é o
   `r05t9`. Meta 1 (12 h): ≤ 360 s/ms.
3. **GPU ociosa ≈ 8 ms por passo** (tempo de parede ≈ soma dos estágios de
   GPU, 2026-10-14). E o teste **v13** (convergência do preditor alpha checada
   no dispositivo, host lendo a cada 4 iterações) foi bit a bit e **não deu
   ganho** (0,151 vs 0,154 s/passo): a GPU fica ocupada o passo todo. Isso
   limita P1 e P13.
4. **A malha do EB_3D_coarse não é exatamente retilínea** (`GPUFV_MESH_REPORT`,
   passo 0 da fase 8): Sf tem componente fora do eixo em 62–78 % das faces
   internas; os vetores de correção não ortogonal são **não nulos em todas as
   faces internas**; magSf, weights e deltaCoeffs têm 65–714 valores
   distintos por direção; V tem 860. Por isso **P6 e P12 não podem ser bit a
   bit neste caso** (tipo P, opt-in do usuário) e a fase 8 ("structured fast
   path") foi suspensa.
5. **Reuso entre correctores já foi medido e descartado** (`phase7-plan.md`
   §11): matriz de p_rgh ~1 ms (metade da montagem é a correção não
   ortogonal, que depende do p_rgh atual) e hierarquia do GMG ~0,5 ms/passo.
6. **Limitados por banda, não por FP64** (§12): `gaussGrad` (~280 B/célula) e
   `beamThermoSources` (~120 B/célula). FP32 ou menos divisões não ajudam
   neles. A auditoria FP32 dos demais (reconstruct, H, divDevTau,
   dotInterpolate) é o item 4 planejado da fase 8.
7. **Varredura red-black fundida** (um kernel por varredura completa) já foi
   feita e é **mais lenta** no EB_3D_coarse (o nível fino, ~9 MB em FP32,
   cabe no L2); fica como opção (`GPUFV_GMG_FUSED`).
8. **Cadeias elemento a elemento**: em v11 somavam ~420 lançamentos e
   ~13 ms/passo (§10, item 2, ganho estimado 6–9 ms); só a junção
   interno+contorno (v16, ~1 ms) foi feita. A maior parte desse custo ainda
   existe — é o alvo de P2, P3, P7 e P8.
9. **A GPU do notebook está limitada a 30 W** (nvidia-smi, `plan.md`), não
   35–140 W da ficha genérica; execuções isoladas variam ±10 % com os clocks.

### 0.2 Status de cada proposta e ganho revisado

Ganhos em ms de GPU por passo no caso base (≈ 100 ms), ainda estimativas,
agora ancoradas nos estágios medidos.

| # | O que os docs dizem | Ganho revisado | Prioridade |
|---|---|---|---|
| P1 | Grafos de sequências fixas (subciclo α, momento) planejados, não feitos; só o V-cycle é grafo | ≤ 3–8 (teto = ociosidade medida) | Média; sobe quando o tempo de GPU cair abaixo do tempo de lançamento do host (~2 155 lançamentos × ~9 µs ≈ 19 ms + lógica de host) |
| P2 | "Fundir cadeias" (§10) e "in place" (§11) não feitos; **remover o trabalho morto (`alphaPhi2`, `alpha2`, `alpha10`) é novo** — a spec da fase 5 confirma que `alphaPhi2` só vale a atribuição final (`phase5-alpha-spec.md`, passo 8) | 2–4 | **Alta** |
| P3 | 3a medido e descartado (~1 ms); 3b–3f = item 5 da fase 8 (planejado, 3–5 ms); **3g (`p` só na escrita) é novo** — a spec diz "p == ... Output only" | 3–5 | **Alta** |
| P4 | **Novo** (v11 tratou só o FCG). T solve = 7,5 ms/passo, ~1,25 ms por resolução de 1 iteração | 0,5–1 | **Alta** (barato) |
| P5 | Atalhos de `beamThermoSources` feitos; **`beamMomentumSources` e update de ε são novos**. Estágio "ε update" = 2,56 ms/passo | 0,5–1 | **Alta** (barato) |
| P6 | = passo 3 da fase 8; correções não nulas → tipo P | 3–6, tipo P | Decisão do usuário; medir antes a magnitude (ver P6) |
| P7 | 7a = decisão 5 do `plan.md` (um kernel de propriedades), nunca implementada; 7c = §11; 7e = plano de 2026-10-09 (um kernel), implementado como 4 operações; **7d (`ddte1` só na escrita) é novo** — H65 da spec da fase 6 confirma que não realimenta | 1,5–3 | **Alta** |
| P8 | `addArrays` aparece nas cadeias do §10; **negação embutida, `assignValues` em 1 kernel e H vetorial em 1 percurso são novos** | 0,5–1,5 | Média |
| P9 | Leituras *pinned* e agrupadas feitas (128 → 92 sincronizações, sem ganho medido); "leituras só de log 1×/passo" listado (< 1 ms); **cache de `sum(V)` e Courant combinados são novos** (o `plan.md` previa uma redução fundida de Co/alphaCo) | < 1 | Baixa enquanto a GPU estiver ocupada |
| P10 | Feito para `FieldOp` (v16, ~1 ms, dentro do ruído); para `fvc/fvm` é novo | ~1 | Baixa–média |
| P11 | 11b descartado (~0,5 ms); varredura fundida feita e mais lenta; armazenamento separado por cor listado como alavanca na fase 3, não testado; **níveis grossos num só bloco é novo** | 1–3 (base); 0,5–1 (r05t9) | Média |
| P12 | = passo 2 da fase 8, **suspenso** (geometria não exata) | 5–10, tipo P | Baixa / decisão do usuário |
| P13 | Proposto (§3 P2b, §9); essência testada no v13 sem ganho | ≤ 2 | Baixa (habilita grafos do passo inteiro) |
| P14 | **Novo** | < 1 hoje (escondido pela GPU ocupada) | Baixa; sobe junto com P1 |
| P15 | Os autores registraram a ideia para `interfaceNormal` ("bitwise long shot", §11), que hoje roda em FP32; **a versão com duas correções é nova** | depende da auditoria FP32 | Baixa até a auditoria achar kernel FP64-bound com divisor repetido |
| P16 | = item 4 da fase 8 (auditoria FP32), planejado; bits 1, 2 e 4 já são padrão (7) | 3–8, tipo A | Média (opt-in do usuário) |
| P17 | Tolerâncias medidas (`r05t9`; tolerâncias de α/T rejeitadas: +12 % de passos); "optimum enthalpy" para o laço ε listado como tipo A; **semi-coarsening em z, BoxMG e Anderson são novos** | potencialmente grande | Decisão do usuário |
| P18 | Limite de 30 W conhecido; HAGS e Linux nativo não discutidos (notebook corporativo) | incerto | Baixa |

### 0.3 Itens dos docs que faltavam nas minhas propostas

* **Armazenamento por direção das matrizes de T e do preditor α** (fase 8,
  passo 4, bit a bit, 3–6 ms estimados, com a ressalva do L2). Observação: o
  smoothSolver do preditor α **já** usa endereçamento por direção nas
  varreduras em bloco estruturado (`BlockCoeffs`, `Solvers.cu`); um A/B com
  `GPUFV_NO_BLOCK_SMOOTH=1` mede quanto esse layout rende antes de levá-lo ao
  DILU-PBiCGStab do T.
* **Matriz do preditor α uma vez por passo** (§11, ~0,5 ms): `phi` e o Δt do
  subciclo não mudam entre os 3 subciclos; muda só a fonte da ddt.
* **`grad(T)` do passo anterior** para a correção não ortogonal da TEqnConst
  (§11; precisa de um contador de versão de campo que garanta T inalterado).
* **BiCGStab com as atualizações de vetor fundidas nas reduções** (Rupp et
  al., arXiv 1410.4054; §9) — complementa P4.
* **Persistência no L2** (`cudaAccessPolicyWindow`) para o nível fino FP32 do
  GMG (§9; evidência fraca).
* **Segundo stream** para estágios independentes (§9, item 6).
* **Laço ε com esquema "optimum enthalpy"** (1/7–1/9 das iterações, Energies
  2019/2021; §9, item 7) — mudança de física, opt-in.
* **Validação longa** t = 0 → 0,06 com os padrões acumulados contra a CPU
  (item 2 da fase 8): é o aceite real das mudanças tipo A/P.

### 0.4 Ordem revisada

1. **Bit a bit, baratos, sobre estágios grandes:** P2, P3b–3g (= item 5 da
   fase 8), P7, P4, P5 → ~8–14 ms/passo somados.
2. **Bit a bit, médios:** P11a, P8, P10, matriz do preditor α 1×/passo,
   `grad(T)` reaproveitado → ~2–5 ms.
3. **P1** (grafos por segmento): até ~8 ms; reavaliar depois dos itens 1–2.
4. **Decisões do usuário** (tipo A/P): `r05t9` (já medido), auditoria FP32
   (P16 / item 4 da fase 8), P6 (com a magnitude medida), P12, P17.

Conta de chegada (estimativa grosseira): os itens 1–3 somam ~13–27 ms por
passo no caso base e ~11–24 ms no `r05t9` (P11 rende menos com menos
V-cycles). "Hoje" = tempo de parede medido nas janelas de 1 ms
(0,058 → 0,059) e de 3 ms (0,056 → 0,059) da fase 8, menos os 3,3 ms das
fusões do laço ε, medidas depois dessas janelas.

| Caso, janela | Hoje (ms/passo) | Passos por ms | Com itens 1–3 (ms/passo) | s/ms |
|---|---|---|---|---|
| base, 1 ms | ≈ 109 | 4 521 | ≈ 82–96 | ≈ 370–430 |
| base, 3 ms | ≈ 104 | 5 140 | ≈ 77–91 | ≈ 395–470 |
| `r05t9`, 1 ms | ≈ 81 | 4 630 | ≈ 57–70 | ≈ 265–325 |
| `r05t9`, 3 ms | ≈ 81 | 5 276 | ≈ 57–70 | ≈ 300–370 |

Com `r05t9`, os itens bit a bit põem a meta 1 (≤ 360 s/ms) ao alcance, mas
na janela de 3 ms o topo da faixa ainda passa um pouco. No caso base, a
meta 1 depende também dos itens tipo A/P (auditoria FP32, P6, P17).

---

## 1. Contexto que importa para as decisões

### 1.1 Hardware e ambiente (inferidos do código e dos fixtures)

| Item | Valor | Fonte |
|---|---|---|
| GPU | NVIDIA RTX 2000 Ada Generation **Laptop** (AD107, 24 SMs, 8 GB) | `ui/tests/fixtures/run.json` |
| Banda de memória | ~256 GB/s (GDDR6 128 bits) | ficha técnica (ref. [9]) |
| L2 | 32 MB | ficha técnica (ref. [9]) |
| FP64 | 1/64 da FP32: ~0,1–0,2 TFLOPS (≈ 70–100 G DFMA/s, depende do limite de potência do notebook) | arquitetura Ada de consumo (ref. [10]) |
| Potência | **limite de 30 W** (nvidia-smi; 2175 MHz e 25 W medidos em execução) | `docs/plan.md`, `docs/phase7-plan.md` |
| Sistema | WSL2 (Windows, driver 552.74, CUDA 12.4, o Nsight não traça kernels) | `KernelTiming.hpp`, `setup_toolchain.sh` |
| Toolchain | CUDA 12.4, GCC 12, `sm_89`, release com `--fmad=true`, build oracle com `--fmad=false` | `CMakeLists.txt`, `core/CMakeLists.txt` |

Ordens de grandeza úteis nessa GPU (caso EB_3D_coarse):

* Malha 45 × 45 × 180 = **364 500 células**, **1 075 275 faces internas**,
  36 450 faces de contorno, bloco único → backend estruturado automático.
* Um campo escalar de célula = 2,9 MB; um campo escalar de face = **8,6 MB**.
  Os arrays de geometria por face (Sf×3, Cf×3, vetores de correção×3, magSf,
  weights, deltaCoeffs, nonOrthDeltaCoeffs) somam ~100 MB, muito acima do L2.
* Ler um array de face da DRAM ≈ 35–40 µs. Uma **divisão FP64 por célula
  ≈ 40–50 µs**; por face ≈ 120–140 µs (uma divisão FP64 custa ~10
  instruções FP64; `sqrt` parecido; `exp` 2–3× mais).
* Ou seja: nessa GPU muitos kernels são limitados por **FP64** ou por
  **banda de DRAM**, e o WSL2 acrescenta **latência de lançamento** e de
  sincronização acima do Linux nativo (ref. [2]).

### 1.2 Custo atual e meta

* Log de fixture (`ui/tests/fixtures/log_excerpt.log`, caso
  `EB_3D_coarse_r05t9_full`, t ≈ 4,2 ms): **~84 ms/passo** (diferenças de
  `ExecutionTime` entre passos), com 6 iterações do laço épsilon (cada uma
  com uma resolução PBiCGStab de 0–1 iteração), 3 resoluções de alpha
  (smoothSolver, 2 iterações cada) e 9 iterações FCG+GMG de p_rgh por passo.
* Commits indicam a meta: tutorial completo em ≤ ~12 h a 0,08 s/passo
  (~300 mil passos com `maxDeltaT 4e-7`).
* *Dos docs (seção 0):* o log acima é do `r05t9` (392 s por ms simulado); com
  as tolerâncias do caso (1e-12) o passo custa 0,112 s (506 s/ms), e o
  tutorial completo tem ~525 mil passos (≈ 4 300 passos por ms na fusão), não
  300 mil. A meta 1 é ≤ 360 s/ms.

### 1.3 Contagem estimada por passo (lida do código, caso r05t9)

| Etapa | Sincronizações host↔GPU | Observação |
|---|---|---|
| `correctCoNum` (Co e Co de interface) | 2 | `EngineAlgebra.cu` `courantFrom` |
| Alpha (3 subciclos) | ~15 | smoothSolver: 1 + 1 por iteração; `printVolumeFraction` 2× por subciclo |
| Térmico (6 iterações ε) | ~17 | PBiCGStab: 1–2 por resolução; `beamEpsilonUpdate` 1; média final 1 |
| Pressão (3 correctores) | ~15 | FCG: 1 + 1 por iteração; `continuityErrors` 1 |
| Fim do passo | 1 | `engine_->synchronize()` |
| **Total** | **~50** | e alguns milhares de lançamentos de kernel/memcpy |

O histórico de commits registra que reduzir de 128 para 92 sincronizações
"não mudou o tempo de forma mensurável" (0,215 s/passo na época). Isso sugere
que **o trabalho de GPU (FP64/banda) dominava** naquele momento — mas não diz
nada sobre o custo de *lançamentos* (lacunas entre kernels sob WDDM/WSL2), que
pode ser grande com milhares de kernels curtos. Por isso o passo 0 é medir.

*Dos docs (seção 0):* a medição já foi feita — ~2 155 lançamentos por passo e
**ociosidade de GPU de só ≈ 8 ms por passo** (parede ≈ soma dos estágios); o
teste v13 de checagem de convergência no dispositivo não deu ganho. Ou seja,
hoje o passo é limitado pelo trabalho da GPU, não pela latência.

### 1.4 O que já foi feito (não refazer)

Do código e dos commits: escalares do FCG calculados uma vez por iteração
(v11); V-cycle do GMG em CUDA graph; V-cycle em FP32 dentro de FCG FP64;
backend estruturado automático; kernels de interface/compressão/limitador
MULES em FP32 (bits 7 por padrão); MULES de passe único; SfHat em cache;
compressão de interface e normal fundidas; atalhos exatos de numerador zero
(`divSkipZero`, `clampedRatio`, células frias em `thermoSources`); leituras
agrupadas e memória *pinned*; pool de matrizes por tipo (sem malloc/free no
laço); constantes do corretor de pressão uma vez por passo; fusões do laço ε
(`beamLatentRhs`, relax dentro de `beamTemperatureMatrix`, máximos do ε num
kernel); gradientes reaproveitados; `FieldOp` interno+contorno num lançamento;
componentes do smoothSolver juntas e endereçamento estruturado nas varreduras.

*Dos docs, também já testado:* varredura red-black fundida do GMG (mais lenta
no EB_3D_coarse, opt-in); K-cycle (−7 % de iterações, custou mais, desligado);
ajustes de pré/pós-varreduras e fator 1,5 (padrão 3/3/1,5 mantido); AmgX
(clássico + Jacobi; FP32 não ajudou); reuso da matriz de p_rgh e da hierarquia
entre correctores (descartados, ~1,5 ms); estudo de tolerâncias (`r05t9`
−22,5 %/ms; tolerâncias 1e-9 para α e T rejeitadas, +12 % de passos); FP32 nos
kernels de interface e no limitador MULES (padrão 7).

---

## 2. Passo 0 — medir antes de escolher (obrigatório)

Ferramentas que já existem:

```bash
# tabela por estágio (GPU ms entre eventos, host ms, alocações) + tabela por kernel
GPUFV_STAGE_TIMING=10 GPUFV_KERNEL_TIMING=1 \
    bash benchmarks/EB_3D_coarse/profile_melt.sh 40 10
# geometria da malha estruturada (para P6 e P12)
GPUFV_MESH_REPORT=1 gpuFVRun -case <caso> -steps 1
```

Árvore de decisão:

1. Some o tempo de todos os kernels da tabela `GPUFV_KERNEL_TIMING` por passo
   e compare com o tempo de parede por passo.
   * **Soma ≪ parede** (lacunas > ~25 %): o passo é limitado por latência de
     lançamento/sincronização → priorize **P1, P8, P9, P10, P13, P14**.
   * **Soma ≈ parede**: limitado pelo trabalho da GPU → priorize
     **P2, P3, P5, P6, P7, P12, P15, P16** (FP64 e banda).
2. Na tabela por kernel, os kernels com `std::exp`, `sqrt` ou divisões FP64
   por célula/face e os passes sobre arrays de face são os candidatos de
   P5/P15/P16 e P2/P3/P12, respectivamente.
3. Contar `cudaGraphInstantiate` do GMG (ver P11): se for instanciado mais de
   uma vez por execução, há chave de grafo instável.

*Dos docs:* essa medição já existe e respondeu ao item 1: a soma dos estágios
de GPU ≈ tempo de parede (ociosidade ≈ 8 ms/passo em 2026-10-14), logo o passo
é limitado pelo trabalho da GPU. Ainda vale rodar a tabela de kernels na
versão atual antes de começar, porque o último perfil publicado é anterior às
fusões do laço ε e ao FP32 = 7.

Política de validação (já usada no projeto):

* **Categoria A — bit a bit**: mesma aritmética, mesma ordem. Validar com
  `benchmarks/EB_3D_coarse/ab_melt.sh 40 "GPUFV_X=0" "GPUFV_X=1"` →
  `IDENTICAL`, mais `tests/run_all.sh` → `ALL PASSED`.
* **Categoria B — arredondamento ("tipo A" no projeto)**: resultados mudam no
  nível do arredondamento (FP32, outra ordem de soma). Validar com
  `run_gpu_1ms.sh` + `compare_1ms.sh` (métricas da poça de fusão contra a CPU)
  e `run_all.sh`.
* **Categoria C — algorítmica**: muda o caminho de iterações (outro
  precondicionador, aceleração do laço ε). Precisa de validação física e de
  decisão do usuário.

Sugestão de padrão de implementação: cada otimização atrás de uma variável
`GPUFV_*` (como `GPUFV_THERMAL_FUSED`, `GPUFV_GMG_GRAPH`), ligada por padrão só
depois de passar no A/B.

---

## 3. Resumo priorizado

> Tabela original, escrita antes da leitura dos docs. **Status, ganhos
> revisados e prioridades atuais estão na seção 0.2.**

Ganhos em ms/passo no EB_3D_coarse (r05t9, ~84 ms/passo), **estimativas** a
confirmar. "Esforço": B = baixo (horas), M = médio (1–3 dias), A = alto (semana+).

| # | Proposta | Cat. | Ganho estimado | Esforço |
|---|---|---|---|---|
| P1 | Captura automática de segmentos (entre sincronizações) em CUDA graphs, com `cudaGraphExecUpdate` a cada passo | A | 5–25 ms (depende das lacunas sob WSL2) | M |
| P2 | Laço alpha: remover trabalho morto (`alphaPhi2`, `alpha2`, `alpha10`) e fundir cadeias de operações de face | A | 2–4 ms | B–M |
| P3 | Corretor de pressão: fundir cadeias de face/célula; reaproveitar o operador de p_rgh e a hierarquia do GMG nos 3 correctores | A | 2–5 ms | M |
| P4 | Solvers: tirar divisões escalares FP64 repetidas por elemento (PCG, PBiCGStab, `normFactor`) | A | 0,5–1,5 ms | B |
| P5 | Atalhos exatos FP64 em `beamMomentumSources` e `beamEpsilonUpdate` | A | 0,5–1 ms | B |
| P6 | Pular a correção não ortogonal em malha ortogonal | A* | 2–5 ms | B |
| P7 | Fundir operações pontuais (`updateProperties`, `correctMixture`, `rhoPhi`, máximos), operações *in place* sem ".new"+memcpy, `p` e `ddte1` só na escrita | A | 1,5–3 ms | M |
| P8 | Álgebra de matrizes em 1 lançamento; negação embutida no laplaciano; `assignValues` em 1 kernel | A | 0,5–1,5 ms | B |
| P9 | Reduções e sincronizações: `sum(V)` em cache, reduções fundidas, Courant combinados, estatística de alpha adiada, `patchFlags_` | A | 0,5–2 ms | B |
| P10 | Um lançamento para interno+contorno nos kernels `fvc`/`fvm`; a célula dona escreve suas faces de contorno | A | 0,3–1 ms | B–M |
| P11 | GMG: níveis grossos num único bloco, atualização da hierarquia 1×/passo, layout red-black | A | 1–3 ms (mais com tolerância 1e-12) | M |
| P12 | Tabelas de geometria para bloco estruturado (substituir arrays de face por tabelas 1-D/2-D) | A | 3–10 ms | A |
| P13 | Convergência no dispositivo com nós condicionais `WHILE` (solvers e laço ε) | A | 1–4 ms além de P1 | A |
| P14 | Overhead de host: regex pré-compilado, memoização de esquemas e controles, ids em vez de nomes, `endl` | A | 0,2–1 ms (mais depois de P1) | B |
| P15 | Divisão por recíproco em cache com correção de Markstein (duas correções) | A** | 0,5–2 ms | M |
| P16 | Mais kernels FP32 e precondicionador do T em FP32 | B | 1–4 ms | M |
| P17 | Algorítmicas: GMG para anisotropia 4:1, interpolação dependente do operador, Anderson no laço ε, escolha do solver de T | C | potencialmente 10–30 % | M–A |
| P18 | Ambiente: HAGS, energia, Linux nativo, modo de espera da CPU | — | 0–20 % | B |

\* bit a bit só se os vetores de correção forem exatamente zero (ver P6).
\*\* bit a bit se a prova/teste da seção P15 for seguida.

---

## 4. Propostas detalhadas

### P1 — Captura automática de segmentos em CUDA graphs (categoria A)

**Problema.** Cada operação do engine lança 1–10 kernels/memcpys no stream
único `stream_` (`EngineImpl.hpp:50`). Por passo há alguns milhares de
lançamentos, muitos de kernels curtos (contornos com 36 mil faces, kernels de
1 thread, segundo estágio do CUB, memsets). Sob WSL2/WDDM o custo por
lançamento e as lacunas entre kernels são maiores que no Linux nativo
(ref. [2], [11]). Hoje só o V-cycle do GMG é um grafo
(`StructuredMg.cu:1026`).

**Proposta.** Um modo de captura automática no engine: o primeiro
enfileiramento depois de uma sincronização inicia `cudaStreamBeginCapture`
(modo `ThreadLocal`); toda função que sincroniza (`Reductions::fetch`,
`Reductions::sum`, `deviceMax/Min`, `synchronize`, `downloadField`,
`beamHeatSource` com `count`, `uploadMatrix`) primeiro encerra a captura,
atualiza/instancia e lança o grafo do segmento, e só então sincroniza.

* Cache de segmentos indexado pelo ordinal do segmento dentro do passo
  (zerado por uma chamada nova `Engine::beginStep()` feita pela sessão em
  `Session::timeStep`).
* Em cada passo, recapturar e chamar `cudaGraphExecUpdate` no executável do
  mesmo ordinal: parâmetros escalares que mudam por passo (Δt, parâmetros do
  feixe, `normFactor`) são atualizados sem mexer nos kernels. Se a topologia
  mudar (passo de escrita, diagnósticos), cair para `cudaGraphInstantiate`.
* Desligar nos 2 primeiros passos (alocações: `cudaMalloc` é proibido durante
  a captura) e quando o contador de alocações (`DeviceAllocationStats`) mudar.
* `StructuredMg::apply` não pode abrir captura aninhada: com o engine
  capturando, usar `applyDirect` (os kernels do V-cycle entram no grafo do
  segmento).

**Pré-requisitos (corrigir antes, todos categoria A):**

* `patchFlags_.upload(...)` faz `cudaMemcpy` síncrono de memória paginável no
  stream legado dentro do passo (`EngineAlgebra.cu:726`, `:885`, `:1031`) —
  é ilegal durante a captura. Subir as máscaras de patch uma vez (são
  constantes por chamador) em buffers próprios. Observação: hoje o buffer
  `patchFlags_` é compartilhado entre MULES, `constrainPressure` e
  `adjustPhi`; só é seguro porque há sincronizações no meio. Se P9/P13
  removerem sincronizações, vira **condição de corrida**.
* `resultField` aloca na primeira chamada (só aquecimento).
* `kernelTiming` já ignora kernels durante a captura; o relatório por estágio
  continua funcionando com eventos fora dos grafos.

**Ganho esperado.** Menos custo de host por lançamento (a captura só grava) e
menos lacunas no GPU (um envio por segmento). Segmentos médios de ~40–60
operações. Se a medição do passo 0 mostrar lacunas grandes, este é o item de
maior retorno.

*Revisão após os docs:* a ociosidade medida é ≈ 8 ms por passo, então o teto
hoje é esse (estimativa 3–8 ms). O lançamento custa ~9 µs de host
(~2 155 por passo ≈ 19 ms), escondido atrás de ~100 ms de GPU; quando as
outras propostas derrubarem o tempo de GPU, o host passa a mandar e P1 (com
P14) vira prioridade. O V-cycle em grafo já mostrou o efeito no caso de
kernels curtos: solve do p_rgh 70,5 → 57 ms (`phase7-plan.md` §8).

**Validação.** `ab_melt.sh` com `GPUFV_GRAPH_SEGMENTS=0/1` → `IDENTICAL`
(mesmos kernels, mesma ordem, mesmos argumentos).

**Risco.** Médio: qualquer chamada síncrona escondida no meio de um segmento
quebra a captura (erro explícito, fácil de achar). Depois de P1, o custo de
host (P14) passa a ser o caminho crítico da recaptura.

---

### P2 — Laço alpha: trabalho morto e cadeias de faces (categoria A)

Arrays de face custam 8,6 MB cada; cada operação de face lê 2 e escreve 1
(~26 MB). No laço alpha há dezenas delas por passo.

**2a. Trabalho morto (remoção pura, bit a bit).** Com `nAlphaSubCycles > 1`:

* `alphaPhi2 = phi - alphaPhi1` dentro de `alphaSolve`
  (`incompressibleVoFModule.C:1082` e `:1150`) é sobrescrito por
  `:1051` antes de qualquer leitura (o único leitor é `rhoPhi`, `:1002`).
  São 9 operações de face por passo jogadas fora (~240 MB de tráfego).
  Manter só quando `nAlphaSubCycles == 1`, na última atualização (último
  corretor, ou logo após o preditor se `nAlphaCorr == 0`).
* `alpha2 = 1 - alpha1` (`:1081`, `:1149`) só é lido depois do preditor
  (`correctMixture`, `updateProperties`): calcular só na última atualização
  do último subciclo (mesma regra acima).
* `alpha10 = alpha1` (`:1109`) só é lido no ramo `aCorr ≥ 1` (`:1135`):
  não copiar quando `aCorr == 0`.
* *Dos docs:* a spec do passo alpha confirma o que basta preservar:
  "Final assignments: `alphaPhi1 = talphaPhi1(); alphaPhi2 = phi -
  talphaPhi1();` ... alpha2 is not recomputed here; it stays the last
  sub-cycle's `1 − α1`" (`docs/phase5-alpha-spec.md`, passo 8). Nada nos
  docs lista essa remoção.

**2b. Escrever direto no destino (sem ".new" + memcpy).**

* `matrixField(eqn, flux, "alphaPhi1UD")` + `assign(alphaPhi1_, ...)`
  (`:1076–1078`): escrever o fluxo direto em `alphaPhi1`.
* `alphaPhi1.new` + `assign` (`:1127`, `:1145–1147`) e `talphaPhi1.new` +
  `assign` (`:1042–1043`): operações elemento a elemento podem ser *in place*
  (cada elemento lê o próprio valor antes de escrever). Hoje `resultField`
  proíbe resultado = entrada por segurança; liberar isso só para `FieldOp`
  elemento a elemento.

**2c. Fundir no passe final de faces do MULES.** O último passe de faces
(`EngineAlgebra.cu:1246` no caminho FP32 e `:1349` no FP64, "phiCorr *= lambda") já tem o
`phiCorr` limitado em registrador. Acrescentar parâmetros opcionais ao
`MulesCall` para, no mesmo passe:
`alphaPhi1 = alphaPhi1 + phiCorr` (aCorr 0) ou
`alphaPhi1 = alphaPhi1 + __dmul_rn(0.5, phiCorr)` (aCorr 1), e no último
corretor de cada subciclo `talphaPhi1 = talphaPhi1 + __dmul_rn(w, alphaPhi1)`
(hoje feito em `alphaPredictor`, `:1041–1043`). Usar
`__dadd_rn/__dmul_rn` para reproduzir o arredondamento das operações
separadas (ver seção 6).

**2d. Fim do preditor.** `alphaPhi2 = phi - talphaPhi1` (`:1051`) e
`rhoPhi = alphaPhi1*rho1 + alphaPhi2*rho2` (`:999–1004`, 3 operações) num
único kernel de faces.

**2e. Relaxação de alpha.** `0.5*alpha1`, `0.5*alpha10`, soma,
`assignValues` (`:1133–1140`) → um kernel de células que escreve `alpha1`
direto (multiplicar por 0,5 é exato fora de subnormais; usar
`__dmul_rn(0.5, x)` mesmo assim).

**Ganho.** ~10 passes de face por subciclo a menos (≈ 0,7–1 GB/passo de
tráfego) → 2–4 ms/passo. **Validação:** `ab_melt.sh` → `IDENTICAL`;
`run_dambreak.sh` (VoF genérico, `nAlphaSubCycles` pode ser 1).

---

### P3 — Corretor de pressão: fusões e reuso dentro do passo (categoria A)

Referências em `session/incompressibleVoFModule.C`, `correctPressure`
(linhas 1272–1375), executado 3× por passo.

**3a. Reusar o operador de p_rgh nos 3 correctores.** Dentro de um passo,
`rAUf` não muda (calculado uma vez em `pressureCorrector`), e para os tipos de
contorno do caso (`fixedFluxPressure` → `gradientInternalCoeffs = 0`;
`totalPressure` → `-deltaCoeffs·γ`, constante) **diagonal, `upper` e
`internalCoeffs` são idênticos** nos três correctores. Mudam só os
`boundaryCoeffs` (valor/gradiente do contorno) e a fonte (`div(phiHbyA)` e a
parte corrigida).

* Montar `diag/upper/internalCoeffs` de `-laplacian(rAUf, p_rgh)` uma vez por
  passo; em cada corretor recalcular só `boundaryCoeffs` e a fonte.
* Com isso o GMG pode **pular `StructuredMg::update`** (`StructuredMg.cu:802`:
  `fineCoefficients`, Galerkin por nível, inversa do nível grosso, conversões
  FP32) nos correctores 2 e 3. Sugestão de API: um "token de operador"
  (`solve(id, name, operatorUnchanged=true)`) passado pela sessão, ou uma
  versão por matriz que o engine incrementa quando diag/upper mudam.
* OpenFOAM recalcula tudo, mas os valores são os mesmos → bit a bit.
* *Dos docs:* os autores mediram e **descartaram** esse reuso
  (`phase7-plan.md` §11): sobra ~1 ms, porque metade da montagem é a correção
  não ortogonal (que depende do p_rgh atual), e ~0,5 ms do GMG. Só vale junto
  com as fusões 3b–3f, se sair quase de graça.
* Condição: só ativar se nenhum patch de p_rgh tiver condição cujo
  `gradientInternalCoeffs` dependa de valores do passo (`mixed`,
  `inletOutlet`, tipos com `valueFraction` dependente de `phi`); o engine pode
  verificar isso pelos `BcKind` do campo.

**3b. `HbyA` num kernel.** `H(U)` (`FvMatrix::H`), `HbyA = rAU*H(U)`
(`:1281`) e `assignValues(HbyA, U, ...)` com até 15 memcpys por patch e
componente (`:1282`, ver P8) → um kernel de células (`__dmul_rn(rAU, h/V)`)
mais um de contorno. `H(U)` não precisa ser armazenado.

**3c. `phiHbyA` num kernel de faces.** `flux(HbyA)` (`:1287`) +
`phiHbyA.0 = flux + rhorAUf*ddtCorr` (`:1289`) + `phiHbyA = phiHbyA.0 + phig`
(`:1298`) → um passe (`phiHbyA.0` só é necessário com `needReference_`).

**3d. Pós-solução num kernel de faces.** `p_rghEqn.flux()` + `phi = phiHbyA +
flux` (`:1327–1328`, com memcpy) + `phig+flux` + divisão por `rAUf`
(`:1331–1332`) → um passe que escreve `phi` e `(phig+flux)/rAUf`. A divisão
por face (1,08 M divisões FP64 ≈ 130 µs por corretor) pode usar P15 com o
recíproco de `rAUf` calculado uma vez por passo.

**3e. Reconstrução de U num kernel.** `reconstruct` + `rAU*reconstruct` +
`U.new = HbyA + ...` + `assignValues(U, U.new, ...)` (`:1333–1336`) → um
kernel de células que escreve `U` + um de contorno com a máscara de patches.

**3f. `div(phiHbyA)` direto na fonte.** `fvc::div` + `matrixAddSource`
(`:1307–1308`) → somar `V*div` na fonte dentro do mesmo kernel de gather.

**3g. `p` só quando necessário.** `p = p_rgh + rho*gh*rhok` + memcpy
(`:1362–1363`) a cada corretor; `p` não é lido durante o passo (só no ramo
`needReference_` e na escrita). Calcular só em passos de escrita,
`prepareWrite` e `getField` (e manter o cálculo por corretor quando
`needReference_`). *Dos docs:* a spec da fase 6 descreve `p == p_rgh +
((ρ·gh)·rhok)` como "Output only".

*Dos docs, para 3b–3f:* é o item 5 da fase 8 ("p_rgh rest: fuse pEqn assembly
and phi/U reconstruction kernels", bit a bit, 3–5 ms), planejado para depois
do item 3 (já feito). O estágio "p_rgh rest" mede 16,4 ms/passo.

**Ganho.** Cada corretor perde ~8–10 passes de face/célula (≈ 200–300 MB) e
~20 lançamentos; mais 2 atualizações do GMG e 2 montagens de laplaciano por
passo → 2–5 ms/passo. **Validação:** `ab_melt.sh` → `IDENTICAL`;
`run_piso.sh`, `run_dambreak.sh`.

---

### P4 — Divisões escalares repetidas por elemento nos solvers (categoria A)

O FCG já calcula `alpha`, `beta` e o teste de singularidade **uma vez** por
iteração (v11). PCG e PBiCGStab ainda dividem escalares de dispositivo **em
cada thread** — n divisões FP64 por kernel (~40 µs cada nessa GPU):

| Onde | Divisões por elemento |
|---|---|
| `Solvers.cu:866` PCG `beta = s[sW]/s[sWOld]` | 1 |
| `Solvers.cu:883, 887` PCG teste de singularidade e `alpha` | 2 |
| `Solvers.cu:1002` PBiCGStab `beta = (s[sR]/s[sRPrev])*(s[sAlpha]/omega)` | 2 |
| `Solvers.cu:1021, 1042` PBiCGStab `alpha = s[sR]/s[sQ]` | 1 + 1 |
| `Solvers.cu:1060–1061` PBiCGStab `alpha`, `omega` | 2 |
| `LduOps.cu:580` `avg = sumPsi[0]/scalar(n)` (todo início de resolução) | 1 |

**Proposta.** Mesmo padrão do FCG: um kernel de 1 thread (ou o último bloco
da redução) grava `alpha/beta/omega/avg/singular` em *slots*; os kernels de
vetor só leem. Mesmos valores → bit a bit. O laço ε faz 6 resoluções de T por
passo (cada uma com 2–3 dessas divisões por elemento) e toda resolução paga a
divisão do `normFactor`. No EB_3D_coarse o PCG só aparece no `pcorr` da
inicialização; a correção vale para outros casos que usam PCG.

*Dos docs:* não está listado (o v11 tratou só o FCG). O estágio "T solve" mede
7,5 ms/passo, ~1,25 ms por resolução de 1 iteração ("start residual, DILU
setup, syncs"). Complementa a ideia de BiCGStab com atualizações fundidas nas
reduções (Rupp et al.), listada no §9 do `phase7-plan.md`.

**Ganho.** ~0,5–1,5 ms/passo. **Validação:** `ab_melt.sh` → `IDENTICAL`;
testes unitários de `tests/unit/testSolvers.cpp`.

---

### P5 — Atalhos exatos FP64 nos kernels do feixe (categoria A)

No mesmo estilo de `divSkipZero`/`coldSkippable`, que o projeto já usa:

**5a. `beamMomentumSources` (`EngineBeam.cu:705–787`), 1× por passo:**

* `DC` (`:718`): divide sempre. Para `mask == 0` (sólido/mascarado, a maior
  parte do domínio) o valor é a constante `DarcyLarge/DarcySmall` (calcular
  no host, mesma divisão IEEE); para `mask == 1`, numerador `+0` →
  resultado `+0`. Caso geral: dividir.
* `magGradAlpha` e `nHatM` (`:730–743`): com `gradAlpha` exatamente zero
  (fora da interface), `sqrt(+0) = +0` e `±0/den = ±0` (den = deltaN > 0
  finito) → pular `sqrt` e as 3 divisões.
* `r = (T - TvapLow)/TSmooth` (`:763`): testar o numerador `≤ 0` **antes** de
  dividir (como já faz `thermoSources`); para células frias `r` não é
  necessário (`mx(r, 0) = +0`).

**5b. `beamEpsilonUpdate` (`EngineBeam.cu:287–301` e `:880–892`), 6× por
passo:**

* `inc = (relax*pc*(T - Tcorr))/deltaTm`: `pc = 0` na maioria das células
  (sem mudança de fase) → numerador `±0` → `inc = ±0` sem dividir
  (deltaTm ≥ small > 0).
* `eq = clamp((T - Ts)/deltaTm, 0, 1)`: mesma lógica de `clampedRatio`
  (`EngineAlgebra.cu:55`): numerador `≤ 0` → `+0`; numerador `≥ deltaTm` →
  `1`; senão dividir.

**Ganho.** 5a ≈ 0,25 ms; 5b ≈ 0,5 ms por passo. **Validação:**
`ab_melt.sh` → `IDENTICAL`; `run_beam_check.sh`, `run_beam_step.sh`.

*Dos docs:* os atalhos de `beamThermoSources` (células frias, `lc` sem mudança
de fase) já foram feitos no item 3 da fase 8 (3,04 → 1,24 ms/passo); os de
`beamMomentumSources` e do update de ε não aparecem. O estágio "ε update" mede
2,56 ms/passo (6 chamadas, incluindo a leitura do resíduo).

---

### P6 — Correção não ortogonal em malha ortogonal (categoria A ou B)

Todos os laplacianos (`laplacianSchemes default Gauss linear corrected`) e
`snGrad corrected` calculam, em cada chamada, um gradiente de Gauss, um
`dotInterpolate` com os vetores de correção (3 arrays de face), uma
multiplicação de faces, uma integral de superfície e uma subtração na fonte
(`Fvm.cu:375–428`; `EngineOperators.cpp`, caso `Fvc::snGrad`). Por passo:
3× p_rgh, 1× U (`divDevTau`, com 27 FMAs por face), 1× T, mais
`snGrad(alpha1)`, `snGrad(rho*rhok)` etc.

Num bloco hexaédrico uniforme alinhado aos eixos (EB_3D_coarse,
`simpleGrading (1 1 1)`), os vetores de correção são zero ou da ordem de
1e-16 (arredondamento de `1 - dx·RN(1/dx)`).

**Proposta.** Em `setMesh`, verificar se **todas** as componentes de
`nonOrthCorrectionVectors` são exatamente `±0` (o `GPUFV_MESH_REPORT` já conta
"nonOrthCorr nonzero" por direção). Se sim, tratar `corrected` como
`uncorrected` em `fvmLaplacian` e `Fvc::snGrad`.

* Se as componentes forem **exatamente zero**: a correção é `±0` em todo
  lugar, e pular é bit a bit, exceto pelo sinal de zeros exatos na fonte
  (`-0 - (-0) = +0`), que não costuma se propagar. O `ab_melt.sh` decide.
* Se houver componentes de ~1e-16: pular é **categoria B** (o termo removido
  tem ordem de 1e-16 relativa ao fluxo); validar com `compare_1ms.sh`.

**Ganho.** 2–5 ms/passo (gradientes de 9 componentes de U e 3 de p/T, passes
de face com 3 arrays de vetores de correção). **Esforço** baixo.

*Dos docs:* este é o passo 3 da fase 8 (estimativa dos autores 3–6 ms:
`dotInterpolate` 3,7 ms mais os gradientes; metade da montagem do p_rgh). O
relatório de malha já respondeu: os vetores de correção são **não nulos em
todas as faces internas** do EB_3D_coarse (zero nas de contorno). Logo, aqui
é **tipo P** e precisa do opt-in do usuário e da regra §7a. A magnitude nunca
foi medida ("presumably blockMesh round-off"). Passo seguinte barato: medir
`max|corr|` e a razão entre o fluxo de correção e o fluxo principal em cada
laplaciano; se ficar no nível de 1e-15, o argumento para o usuário é o mesmo
das contrações FMA já aceitas.

---

### P7 — Operações pontuais fundidas e trabalho só na escrita (categoria A)

**7a. `updateProperties`** (`beamWeldFoamModule.H:116–188`): ~40 chamadas de
`FieldOp` (cada uma lê 2 e escreve 1 array de célula + contorno) para `cp`,
`kappa`, `TSolidus`, `TLiquidus`, `LatentHeat`, `beta`, `rhok` e
intermediários (`cp.l`, `cp.el`, `cp.1-eps`, ...) que ninguém mais lê. Um
kernel (`beamProperties`) lendo `alpha1`, `alpha2`, `epsilon1`, `T` e escrevendo
só os 7 campos finais, com a aritmética de cada operação separada
(`__dmul_rn/__dadd_rn/__dsub_rn`, ver seção 6). Do mesmo jeito que
`beamThermoSources`/`beamMomentumSources` já foram feitos.

**7b. `correctMixture`** (`incompressibleVoFModule.C:898–931`): 12 operações
→ 1 kernel que escreve `rho` direto (o `rho_0` já foi copiado no início do
passo), `nu.num` (usado como `mu`) e `nu`.

**7c. Operações *in place*.** Liberar resultado = entrada para `FieldOp`
elemento a elemento e trocar os pares `op(..., "X.new", ...)` +
`assign(X, "X.new")` por escrita direta (`phi.new`, `p.new`, `alphaPhi1.new`,
`talphaPhi1.new`, `fusionZone.new`, `Tmax.new`, `rho.new`).

**7d. Só na escrita.** `ddte1 = fvc::ddt(epsilon1)`
(`beamWeldFoamModule.H:719–726`) é só diagnóstico escrito: calcular em passos
de escrita e em `prepareWrite` (como `Num_divU`, `nneps1`). O mesmo para `p`
(P3g) e para o `"rho*gh*rhok"` usado só por `p`.

**7e. Máximos acumulados.** `updateRunningMaxima`
(`beamWeldFoamModule.H:237–246`): 4 operações + 2 memcpys → 1 kernel in place.

**Ganho.** 1,5–3 ms/passo e ~60 lançamentos a menos. **Validação:**
`ab_melt.sh` → `IDENTICAL` (os arquivos escritos incluem esses campos).

*Dos docs:* 7a era a decisão de projeto 5 do `plan.md` ("cp, κ, Ts, Tl, L, β e
ρk num único kernel") e nunca foi implementada assim; 7e era "one fused max
kernel per step" no plano de 2026-10-09; 7c está nos itens restantes do §11
(~1 ms). 7d é novo: a hipótese H65 da spec da fase 6 diz que os diagnósticos
de escrita (inclusive `ddte1`) não realimentam.

---

### P8 — Álgebra de matrizes e atribuições com menos lançamentos (categoria A)

* `FvMatrix::add` (`FvMatrix.cu:566`) lança até 8–9 kernels/memcpys (diag,
  upper, lower, source, internalCoeffs, boundaryCoeffs, ffc×2); `negate`
  (`:668`) até 8; `reset` (`:408`) 3 memsets. Um kernel genérico com uma
  lista de segmentos `(dst, src, n, op)` nos parâmetros resolve cada chamada
  com 1 lançamento. Operações elemento a elemento → bit a bit.
* **Negação embutida no laplaciano** de `pEqn` (`incompressibleVoFModule.C:1305–1306`):
  um parâmetro `sign` em `fvmLaplacian` que escreve os coeficientes já
  negados. Como a negação é exata e `a - b = -(b - a)` em arredondamento ao
  mais próximo, `negSumDiag` sobre `upper` negado dá exatamente `-diag` → bit
  a bit (a única diferença possível é o sinal de uma diagonal exatamente zero,
  que não ocorre com coeficientes positivos). Os termos de fonte da parte
  corrigida têm contração FMA implícita (seção 6): escrever a forma negada
  explicitamente. Economiza um passe completo sobre a matriz 3× por passo.
* `EngineImpl::assignValues` (`EngineAlgebra.cu:642`) faz 1 memcpy interno +
  1 memcpy **por patch e por componente** (até 15 para U, 2× por corretor).
  Trocar por 1 kernel usando `boundaryFacePatch` e uma máscara de patches no
  dispositivo (subida uma vez por máscara distinta).
* `FvMatrix::H` para vetores percorre a lista de faces 4× por componente
  (`FvMatrix.cu`, `HN<3>`): percorrer uma vez acumulando as 3 componentes
  (cada componente mantém sua ordem de soma) → bit a bit, menos leituras.

**Ganho.** 0,5–1,5 ms/passo (sobretudo latência). **Validação:** `ab_melt.sh`.

---

### P9 — Reduções e sincronizações (categoria A)

* **`sum(V)` em cache**: recalculado com CUB (2 lançamentos) em
  `courantFrom`, `volumeFractionStats` e `continuityErrors`
  (`EngineAlgebra.cu`, ~12× por passo). Calcular uma vez em `setMesh` com a
  mesma redução → mesmos bits.
* **Courant combinados**: `courantNumber` e `interfaceCourantNumber` fazem o
  mesmo gather de `|phi|` e cada um sincroniza. Um kernel com as duas somas e
  uma leitura → 1 sincronização a menos por passo.
* **Reduções fundidas**: `volumeFractionStats` (soma, mínimo, máximo) e
  `continuityErrors` (2 somas) num kernel cada. Os máximos/mínimos são exatos
  em qualquer ordem; as somas só alimentam linhas de log (média de Co,
  fração de volume, erro de continuidade) → **os campos ficam bit a bit**,
  só os últimos dígitos do log podem mudar (manter CUB nas somas se o log
  também precisar ser idêntico).
* **`printVolumeFraction` adiado** (6 sincronizações por passo,
  `incompressibleVoFModule.C:1075` e `:1166`): calcular em *slots* sem
  sincronizar e buscar junto com a próxima sincronização inevitável;
  acumular as linhas de log do preditor alpha num buffer e imprimir na ordem
  original no fim do preditor (por precaução: o parser de log da UI,
  `ui/gpufv_ui/adapter/logparse.py`, e os scripts de benchmark leem o log).
* **Kernels de 1 thread** do FCG (3 por iteração) e `slots()` com memset a
  cada chamada: com uma redução própria de 2 estágios, o bloco final calcula
  os escalares derivados (menos lançamentos; a ordem de soma muda →
  categoria B, a menos que se reproduza a árvore do CUB).
* `patchFlags_` (ver P1).

**Ganho.** 0,5–2 ms/passo. **Validação:** `ab_melt.sh` → `IDENTICAL`
(campos).

---

### P10 — Um lançamento para interno e contorno (categoria A)

O `FieldOp` já faz interno+contorno num lançamento (v16), mas os operadores
`fvc`/`fvm` ainda lançam 2 kernels: `interpolateN`, `snGradUncorrectedN`,
`dotInterpolateLinearN`, `schemeWeights`, `linearUpwindCorrectionN`,
`fvcDdt`, `ddtCorr`, `multiplySurface`, `addSurface`, `FvMatrix::flux`, etc.
(`FvcInterpolate.cu`, `FvcGrad.cu`, `FvcDdt.cu`, `FvMatrix.cu`).

* Kernels de face: um grid com `nCells` (estruturado) ou `nInternalFaces`
  threads + `nBoundaryFaces` threads, com desvio pelo índice.
* Kernels de gather em célula seguidos de um passe de contorno que lê o valor
  da célula dona (`gaussGrad`, `surfaceIntegrate` + `correctResultBoundary`,
  `A()`, `H()`, `reconstruct`, `average`): cada face de contorno tem uma só
  célula dona, então **a thread da célula pode escrever suas faces de
  contorno** logo depois de calcular o valor (mesma fórmula) → 1 lançamento.
  No backend estruturado a célula conhece suas faces de contorno pela tabela
  `sideFace` (só células da superfície do bloco).

**Ganho.** ~40–80 lançamentos a menos por passo (0,3–1 ms sob WSL2, menos
depois de P1).

---

### P11 — Multigrid geométrico (categoria A)

**11a. Níveis grossos num único bloco.** O V-cycle FP32 tem ~14 nós por nível
(6 meias-varreduras antes e depois, restrição, prolongamento). No EB_3D_coarse
os níveis são 45×45×180 → 23×23×90 → 12×12×45 → 6×6×23 → 3×3×12 → 2×2×6. Os
níveis com ≤ ~8 mil células (12×12×45 em diante) são limitados por latência
(problema conhecido de GMG em GPU, ref. [4]). Um kernel de um bloco
(1024 threads, `__syncthreads()` entre fases) que faz todos esses níveis e a
solução densa substitui ~45 nós do grafo por 1. Mesma aritmética por célula
e mesma ordem → bit a bit em relação ao V-cycle FP32 atual.

**11b. Atualizar a hierarquia uma vez por passo.** Ver P3a. *Dos docs:*
medido em ~0,5 ms/passo e descartado.

**11c. Estabilidade da chave do grafo.** `GraphKey` inclui os ponteiros `r`,
`w`, `D`, `l` (`StructuredMg.hpp`, `StructuredMg.cu:1026–1084`), que vêm do
`ScratchPool`. Medir quantas vezes `cudaGraphInstantiate` roda numa execução
longa; se mais de uma vez, usar buffers fixos do próprio `StructuredMg` (copiar
`r` para dentro) ou `cudaGraphExecUpdate` em vez de reinstanciar.

**11d. Layout red-black.** As meias-varreduras acessam uma célula sim, outra
não (`sweep`, `StructuredMg.cu:241–276`), lendo todos os setores. Guardar cada
nível separado por cor (permutação na conversão FP64→FP32 que já existe em
`applyDirect`) faz cada meia-varredura ler só memória contígua da própria cor.
A varredura fundida (`GPUFV_GMG_FUSED`) foi mais lenta quando o nível cabe no
L2; o layout red-black é uma alternativa diferente. *Dos docs:* a fase 3 já
listava "armazenamento dos coeficientes separado por cor" como alavanca (não
testado); com o nível fino no L2 o ganho tende a ser pequeno no EB_3D_coarse
e maior em malhas como LasSim_1 (1,35 M células).

**Ganho.** 1–3 ms/passo no caso base (43,6 V-cycles/passo medidos);
0,5–1 ms no `r05t9` (11,6 iterações/passo). 11a é o único item novo de GMG
com ganho provável no EB_3D_coarse.

---

### P12 — Tabelas de geometria para bloco estruturado (categoria A)

Os kernels de face e de gather leem, por face, Sf (3 doubles), magSf,
weights, deltaCoeffs, nonOrthDeltaCoeffs, às vezes Cf (3) e vetores de
correção (3): em geral mais bytes de geometria que de campo. Em um bloco
estruturado, cada grandeza costuma ser função de um índice 1-D (ao longo da
direção) ou 2-D (transversal). O `GPUFV_MESH_REPORT` (`Engine.cpp:69–223`) já
verifica exatamente isso ("f(1-D along)", "f(2-D across)", "distinct").

**Proposta.** Em `setMesh`, para cada direção e grandeza para a qual a
propriedade valer **bit a bit**, construir uma tabela pequena (nx, ny·nz, ...
entradas) e acessar por `(direção, i, j, k)`; os laços estruturados
(`InternalFacesByCell`, `forEachCellFaceNb`) já conhecem a direção e os
índices de cada face. Onde a propriedade não valer, manter o array.
Mesmos valores → bit a bit. A tabela 2-D de magSf de x tem 45×180 entradas
(65 KB) e fica no L1/L2.

**Ganho.** Redução grande do tráfego DRAM em praticamente todos os kernels de
face (estimativa 3–10 ms/passo). **Esforço** alto (abstrair o acesso a
`MeshPtrs` em todos os kernels). Provavelmente é o que o "Phase 8 step 0"
(relatório de malha) preparava — conferir `docs/phase8-plan.md`.

*Dos docs:* é o passo 2 da fase 8, **suspenso**. O relatório de malha mostrou
que no EB_3D_coarse nenhuma grandeza é função exata de índice 1-D ou 2-D
(65–714 valores distintos por direção; Sf com componentes fora do eixo), então
tabelas exatas são impossíveis e geometria calculada seria tipo P. Faz sentido
para malhas exatamente retilíneas ou maiores que o L2 (LasSim_1), ou se o
usuário aceitar tipo P aqui.

---

### P13 — Convergência no dispositivo com nós condicionais (categoria A)

CUDA 12.3+ tem nós condicionais `IF`/`WHILE` em grafos; o corpo pode ser
preenchido por captura (`cudaStreamBeginCaptureToGraph`) e os nós podem ser
aninhados (ref. [1], [3]). O toolchain do projeto é CUDA 12.4 → disponível.

**Proposta.**

1. Mover para memória de dispositivo os escalares hoje passados por valor e
   decididos no host: `normFactor` (`Solvers.cu:883`), `minIter/maxIter`,
   tolerâncias, contador de iterações, `finalResidual`, flags de convergência
   e singularidade.
2. Para cada solver (PBiCGStab, FCG+GMG, smoothSolver): grafo = início
   (resíduo inicial + teste) + nó `WHILE` cujo corpo é uma iteração + um
   kernel de 1 thread que avalia `checkConvergence` exatamente como hoje e
   chama `cudaGraphSetConditional`. O host lê o registro de desempenho uma vez
   no fim (mesmos números de iterações e resíduos → bit a bit).
3. Laço ε (`beamWeldFoamModule.H:651–693`) como `WHILE` externo contendo a
   resolução de T (`WHILE` aninhado); registros de desempenho de cada
   iteração num array (até `maxTempCorrector` = 100) impressos depois, na
   mesma ordem.
4. Com 1–3 e P1, o passo cai para ~2–3 sincronizações (fim do passo e Courant).

**Ganho.** ~45 sincronizações/passo a menos e os lançamentos de iteração
somem; 1–4 ms além de P1 (mais se a latência de sincronização no WSL2 for
alta). **Risco.** Alto em esforço; CUB funciona dentro de captura com saída no
dispositivo (evitar chamadas de biblioteca que sincronizam, cf. ref. [3]).

*Dos docs:* a essência foi testada no v13 (convergência do preditor α checada
no dispositivo, leitura a cada 4 iterações): bit a bit e **sem ganho**,
porque a GPU está ocupada o passo todo; o mesmo item para o T foi abandonado.
Rebaixado: só vale como habilitador de um grafo do passo inteiro, depois que
o passo ficar limitado pelo host.

---

### P14 — Overhead de host (categoria A)

* **`std::regex` construído a cada busca**: `Schemes.cpp:76` e
  `Dictionary.cpp:249` criam `std::regex(...)` dentro do laço de procura em
  toda chamada com chave de padrão (ex.: `"alpha.phase1.*"`, `"pcorr.*"` em
  `fvSolution`, consultados a cada resolução de alpha). Pré-compilar em
  `set()`.
* **`Schemes::lookup` copia todas as entradas** da categoria em dois vetores
  de pares de strings a cada chamada (`Schemes.cpp:120–123`) e depois
  tokeniza. Memoizar o resultado por nome (`unordered_map<string, ...>`),
  invalidado em `setSchemes`. Idem `SolverSettings::controls` (copia o
  `Dictionary` a cada `solve`, `EngineOperators.cpp:1425`).
* **Nomes → ids**: cada `fvc/fvm/fieldOp` constrói `std::string` e faz hash
  2–4 vezes (`namedField`, `resultField`). Resolver ids uma vez na sessão
  (ou cache por ponteiro `const char*`).
* **Log**: `Info << ... << endl` faz *flush* a cada linha (dezenas por
  passo). Usar `nl` e um flush por passo.
* `std::getenv` por chamada em `solve`/GMG: ler uma vez.

**Ganho.** 0,2–1 ms/passo hoje; fica mais importante depois de P1 (a
recaptura executa todo o código de host a cada passo).

---

### P15 — Divisão por recíproco em cache, com correção exata (categoria A, com prova)

Vários divisores se repetem: `V` (constante da malha; divisão em todo
`surfaceIntegrate`, `gaussGrad`, `A()`, `H()`, Courant, continuidade), a soma
de `magSf` em `average`, `relax` (`d /= relax` em `FvMatrix.cu:207` e em
`beamTemperatureMatrix`), `rDeltaT` no MULES, `TSmooth`, `deltaT`, `D[c]` nas
varreduras de Gauss-Seidel, `rD[nb]` na fatoração DIC/DILU
(`Solvers.cu:151`), `rAUf` nos 3 correctores.

**Ideia.** Guardar `y = RN(1/b)` (calculado com a divisão IEEE do CUDA) e
fazer, para cada `a/b`:

```
q0 = a*y                 (DMUL)
r0 = fma(-b, q0, a)      (resíduo; pode arredondar, a 2ª correção cobre)
q1 = fma(r0, y, q0)      (agora fiel: erro < 1 ulp)
r1 = fma(-b, q1, a)      (exato, porque q1 é fiel)
q  = fma(r1, y, q1)      (= RN(a/b) pelo teorema de Markstein)
```

O teorema de Markstein garante arredondamento correto com **uma** correção se
`y = RN(1/b)` e `q0` estiver a menos de 1 ulp de `a/b` (ref. [5], [6]);
`RN(a*y)` pode errar até ~2 ulp perto do topo de uma binada, por isso a
**segunda correção**. São 5 instruções FP64 contra ~10 da divisão completa.
Como a divisão correta é única, o resultado coincide com `/`.

Obrigatório: caminho de fallback para `a == 0` (sinal do zero), `b` não
finito, `y` não finito, e quocientes/resíduos perto de subnormais ou de
overflow (usar a divisão normal nesses casos). Teste unitário exaustivo
(10⁹ pares aleatórios + os campos reais do caso) comparando bits com `/`,
e `ab_melt.sh` → `IDENTICAL`.

**Ganho.** 0,5–2 ms/passo nessa GPU. **Prioridade** média: fazer depois de
P4/P5 (que eliminam divisões em vez de baratear).

*Dos docs:* os autores anotaram a mesma ideia para `interfaceNormal` (um
recíproco + correção FMA por componente, "bitwise long shot",
`phase7-plan.md` §11), que depois passou a rodar em FP32. Como `gaussGrad` e
`beamThermoSources` são limitados por banda (§12), as divisões por `V` neles
não pesam. Aplicar P15 só aos kernels que a auditoria FP32 (item 4 da fase 8)
apontar como limitados por FP64 e com divisor repetido.

---

### P16 — Mais FP32 onde é seguro (categoria B)

Seguindo o padrão `Fp32Kernel` (`UnstructuredMesh.hpp:20–40`), com validação
pelas métricas da poça de fusão:

* `dotInterpolate` de `divDevTau` (27 FMAs FP64 por face, ~0,35 ms) e a
  correção linearUpwind de U (gathers de 9 componentes por face): são termos
  explícitos de correção.
* `beamViscousDissipation` (produtos de tensores por célula).
* ~~Divisões de `gaussGrad`~~ — *dos docs:* `gaussGrad` é limitado por banda
  (~280 B/célula), FP32 não ajuda (§12 do `phase7-plan.md`).
* **Precondicionador DILU do T em FP32** (armazenamento e aritmética),
  mantendo o PBiCGStab em FP64 (mesma ideia do V-cycle FP32; refs. [7], [8]).
  Pequeno ganho aqui porque o T converge em 0–1 iteração.

Cada item atrás de um bit novo de `GPUFV_FP32_KERNELS`, validado com
`run_gpu_1ms.sh` + `compare_1ms.sh`.

*Dos docs:* isto é o item 4 da fase 8 ("FP32 audit", estimado em 3–8 ms):
primeiro medir bytes/ms por kernel na tabela de kernels para achar os que
ainda são limitados por FP64 (candidatos: reconstruct, H, divDevTau,
dotInterpolate). Os bits 1, 2 e 4 já são padrão (7) e passaram na regra §7a.

---

### P17 — Mudanças algorítmicas (categoria C, decisão do usuário)

* **Anisotropia 4:1 no GMG.** Células de 66,7 × 66,7 × 33,3 µm: o
  acoplamento em z é ~4× o de x/y. O alisador red-black pontual e a agregação
  2×2×2 perdem eficiência com anisotropia. Opções: semi-coarsening só em z no
  primeiro nível (fica isotrópico) e depois 2×2×2; ou alisador por linhas em
  z (tridiagonal por coluna, Thomas/PCR) (ref. [12]). Deve reduzir iterações
  do FCG.
* **Interpolação dependente do operador** (Black Box Multigrid de Dendy,
  robusta a coeficientes descontínuos como 1/ρ com razão ~1000) no lugar da
  agregação constante por partes com sobrecorreção 1,5 (ref. [13]).
  Estênceis grossos de 27 pontos: custo maior por ciclo, menos ciclos.
* **Aceleração de Anderson no laço ε** (m = 1–2), aplicada a ε entre
  iterações: há relato de redução de iterações de Picard em problemas de
  mudança de fase com volumes finitos (ref. [14]). No log, o laço faz sempre
  ~6 iterações e as últimas 1–2 têm resolução de T com 0 iterações (só o
  ε ainda está convergindo, com relaxação 0,95).
* **Solver de T**: com convergência em 0–1 iteração, `smoothSolver
  symGaussSeidel` ou `PBiCGStab diagonal` podem custar menos que
  `PBiCGStab DILU` (fatoração + 2 aplicações + 2 produtos). É escolha do
  `fvSolution` do usuário.
* **Tolerâncias** (`r05t9` contra `1e-12`): já estudadas no projeto
  (commit `f4cb5bb`); decisão do usuário.

*Dos docs:* `r05t9` dá −22,5 % por ms simulado (−19,4 % numa janela de 3 ms),
métricas da poça dentro de uma célula, mas α chega a 1 + 4,8e-8 (o `r05`, que
mantém a tolerância 1e-12, evitou isso). Afrouxar α e T para 1e-9 foi
**rejeitado** (+12 % de passos). Para o laço ε os autores listaram um esquema
"optimum enthalpy" (1/7–1/9 das iterações do método por fonte, Energies 2019
e 2021) como mudança de física opt-in. Semi-coarsening em z, BoxMG e Anderson
não aparecem nos docs. Observação dos docs sobre os precondicionadores: o
DILU multicolor faz 1,3–2× as iterações do OpenFOAM, e o symGS red-black se
comporta como Gauss-Seidel direto.

---

### P18 — Ambiente (sem código)

* Notebook na tomada, plano de energia "máximo desempenho", painel NVIDIA
  "preferir desempenho máximo"; conferir clocks com `nvidia-smi -q -d CLOCK`
  durante a execução. *Dos docs:* esta GPU está **limitada a 30 W**
  (nvidia-smi), abaixo da faixa genérica de 35–140 W; o limite vem do
  fabricante do notebook. Os docs apontam uma GPU de datacenter (FP64 a taxa
  cheia, 2–3 TB/s) como a alavanca que sobra se as otimizações não bastarem.
* Testar *Hardware-accelerated GPU scheduling* (HAGS) ligado e desligado no
  Windows com um microbenchmark de lançamento nulo: não há medição publicada
  para WSL2 (ref. [2], [11]).
* Linux nativo, se possível: a NVIDIA aponta a latência de lançamento como a
  principal diferença entre WSL2 e Linux nativo (ref. [2]).
* `cudaSetDeviceFlags(cudaDeviceScheduleSpin)` explícito para a menor
  latência de sincronização; alternativa de *polling* de flag em memória
  *pinned* mapeada (relatos de ser mais rápido que `cudaStreamSynchronize`,
  ref. [15]).

---

## 5. Ordem sugerida de execução

**Substituída pela seção 0.4** (que usa os estágios medidos dos docs). A
ordem original, feita sem os docs, punha P1 e P6 cedo; os docs mostraram que
a GPU quase não fica ociosa (P1 rende pouco por enquanto) e que P6 não é bit a
bit nesta malha.

Cada passo com A/B (`ab_melt.sh`), `run_gpu_melt.sh 200` para s/passo e
`run_all.sh` antes de commitar; compare por estágio (tabela de 10 passos), não
só por s/passo, porque os clocks variam ±10 % entre execuções. Para mudanças
tipo A/P, o critério é segundos por ms simulado e a checagem de 1 ms
(`run_gpu_1ms.sh` + `compare_1ms.sh`). A validação em GPU precisa rodar na
máquina do usuário (WSL2 com a RTX 2000 Ada), que tem
`reference/EB_3D_coarse_melt`.

---

## 6. Armadilhas de exatidão ao fundir kernels (ler antes de P2, P3, P7, P8)

* **Contração FMA.** O build release compila com `--fmad=true`: dentro de um
  kernel o compilador funde `a*b + c` em FMA. Operações que hoje estão em
  kernels separados nunca são contraídas entre si; ao juntá-las num kernel, a
  contração pode aparecer e mudar bits. Usar `__dmul_rn`, `__dadd_rn`,
  `__dsub_rn`, `__fma_rn` explicitamente para reproduzir cada operação
  original (o código já faz isso em muitos lugares).
* **Contrações implícitas existentes.** Alguns kernels atuais têm expressões
  que o compilador **pode** contrair (ex.: `S[i] - m.V[i % nC]*dv[i]` em
  `Fvm.cu:57`, `U[f]*psi[N] - L[f]*psi[P]` em `FvMatrix::flux`,
  `t1 + omvf*t2` nos contornos). Antes de mover uma dessas expressões para
  outro kernel, tornar a forma explícita num commit separado e confirmar com
  `ab_melt.sh` (ou `cuobjdump -sass`) que o resultado não mudou.
* **Ordem de soma** dos gathers (faces da célula em ordem crescente) não pode
  mudar; acumular componentes em paralelo num só percurso é permitido (cada
  componente mantém sua ordem).
* **Sinais de zero e NaN**: `max/min` do OpenFOAM são ternários (`ofMaxS`),
  não `fmax`; `pos0(-0) = 1`. Preservar.
* **Faces de patches vazios** e patches de restrição (symmetry) têm
  tratamento próprio nos passes de contorno.
* **Grafos**: ponteiros capturados precisam ser estáveis (o `ScratchPool` é
  determinístico depois do aquecimento); nada de alocação, `cudaMemcpy`
  síncrono ou sincronização dentro de um segmento capturado.
* **Remover sincronizações** expõe condições de corrida em buffers
  compartilhados escritos pelo host (`patchFlags_`, `hostScalar_`).

---

## 7. Ideias avaliadas e descartadas (para não perder tempo)

* **Trocar gathers por scatter com atomics**: quebra a ordem de soma (não é
  bit a bit) e atomics FP64 são lentos em GPU de consumo.
* **Pré-calcular valores de face para não interpolar duas vezes nos
  gathers**: troca ~2 operações FP64 por face por 16 B/face de tráfego —
  pior nessa GPU (256 GB/s).
* **Reordenar células por cor para DIC/DILU/Gauss-Seidel no bloco
  estruturado**: no layout de faces do blockMesh as 3 faces "+" de uma célula
  são consecutivas, então as leituras de coeficientes já são quase contíguas;
  ganho pequeno (diferente do GMG, P11d, onde os níveis têm layout próprio).
  *Dos docs:* os autores estimam 3–6 ms para **armazenamento por direção**
  das matrizes de T e do preditor α (fase 8, passo 4), com a ressalva do L2.
  Minha leitura sugere a ponta baixa dessa faixa; medir com
  `GPUFV_NO_BLOCK_SMOOTH=1` contra o padrão (o smoothSolver já tem o caminho
  por direção) antes de investir.
* **Varredura red-black fundida no GMG** (um kernel por varredura completa):
  *dos docs*, implementada e mais lenta no EB_3D_coarse (o nível fino cabe no
  L2); fica como opção para malhas maiores.
* **Reuso da matriz de p_rgh e da hierarquia do GMG entre correctores**:
  *dos docs*, medidos em ~1 ms e ~0,5 ms por passo e descartados.
* **Checar a convergência a cada k iterações / no dispositivo**: *dos docs*,
  testado no preditor α (v13), bit a bit e sem ganho com a GPU ocupada.
* **AmgX em FP32** (`dFFI`): *dos docs*, ~10 % mais rápido por ciclo e não
  convergiu a 1e-12; `dDFI` é recusado pelo AmgX 2.5 com CUDA ≥ 10.1.
* **Tolerâncias 1e-9 para α e T**: *dos docs*, rejeitadas (+12 % de passos).
* **Vários streams para concorrência**: os kernels de 365 mil células já
  ocupam os 24 SMs; o ganho ficaria nos kernels de contorno, que P10 e P1
  resolvem melhor.
* **Emulação de FP64 com pares de float (double-float)**: não é IEEE, o
  alcance de expoente do float não comporta constantes como 1e18 do Darcy.
* **`__ldg`/dicas de cache**: em `sm_89` as leituras globais já passam pelo
  L1; ganho desprezível.
* **AoS para vetores**: o layout por componente (SoA) atual é o correto para
  acesso coalescido.

---

## 8. Referências (pesquisa web de 2026-10-18)

1. NVIDIA, *Dynamic Control Flow in CUDA Graphs with Conditional Nodes* —
   https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes
2. NVIDIA, *Leveling up CUDA Performance on WSL2 with New Enhancements* —
   https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements
3. NVIDIA, CUDA Graphs constraints (nós condicionais desde CUDA 12.3) —
   https://docs.nvidia.com/dl-cuda-graph/cuda-graph-basics/constraints.html ;
   referência `cudaConditionalNodeParams` (12.3.2) —
   https://docs.nvidia.com/cuda/archive/12.3.2/cuda-runtime-api/structcudaConditionalNodeParams.html ;
   fórum sobre cuBLAS dentro de corpo `WHILE` —
   https://forums.developer.nvidia.com/t/calling-cublassnrm2-inside-a-graph-with-while-conditional-node/335331
4. NVIDIA, *High-Performance Geometric Multi-Grid with GPU Acceleration*
   (níveis grossos limitados por latência) —
   https://developer.nvidia.com/blog/high-performance-geometric-multi-grid-gpu-acceleration/
5. J. Harrison, slides sobre divisão no IA-64 (teorema de Markstein) —
   https://www.cl.cam.ac.uk/~jrh13/slides/tphols-15aug00/slides.pdf
6. *Inexactness and Correction of Floating-Point Reciprocal, Division and
   Square Root* (arXiv 2404.00387) — https://arxiv.org/abs/2404.00387
7. *A Nested Krylov Method* (precisão mista, arXiv 2505.20719) —
   https://arxiv.org/html/2505.20719v1
8. KIT, precondicionadores com armazenamento em precisão reduzida —
   https://publikationen.bibliothek.kit.edu/1000138398/141621658
9. Notebookcheck, *NVIDIA RTX 2000 Ada Generation Laptop GPU* (256 GB/s,
   L2 32 MB, 3072 núcleos, TGP 35–140 W) —
   https://www.notebookcheck.net/NVIDIA-RTX-2000-Ada-Generation-Laptop-GPU-Benchmarks-and-Specs.744893.0.html
10. PC Games Hardware, teste da RTX 4060 (AD107; razão FP32:FP64 de 64:1 na
    família Ada de consumo) —
    https://www.pcgameshardware.de/Geforce-RTX-4060-Grafikkarte-279649/Tests/Geforce-RTX-4060-Preis-Release-Benchmarks-Test-1422644/2/
11. Fórum NVIDIA, latência de lançamento sob WDDM —
    https://forums.developer.nvidia.com/t/very-slow-kernel-launches/37345
12. Manea & Tchelepi, semi-coarsening com relaxação por linhas em GPU —
    https://suetri-b.stanford.edu/publications/conference-papers/massively-parallel-semicoarsening-multigrid-linear-solver-multi-core
13. Dendy, Black Box Multigrid / coeficientes descontínuos —
    https://grandmaster.colorado.edu/copper/2007/abs/Dendy.htm
14. CFC 2025, Picard–Anderson em problemas de mudança de fase com volumes
    finitos — https://cfc2025.iacm.info/event/contribution/c419c9a8-b66a-11ef-9e02-000c29ddfc0c
15. Fórum NVIDIA, `cudaStreamSynchronize` mais lento que *polling* de flag —
    https://forums.developer.nvidia.com/t/cudastreamsynchronize-is-much-slower-than-polling-on-a-flag-for-kernel-completion/239654
16. SPUMA, porte de OpenFOAM para GPU (contexto) — https://arxiv.org/abs/2512.22215
