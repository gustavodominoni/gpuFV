# Propostas de melhoria de velocidade do solver gpuFV

Análise feita em 2026-10-18 sobre o commit `39d5658` (branch `main`), apenas a
partir do código-fonte (`core/`, `session/`, `apps/`, `benchmarks/`, `tests/`,
fixtures de `ui/tests/fixtures/`) e do histórico de commits. **A pasta `docs/`
não foi lida**, a pedido do usuário. Nenhuma linha de código foi alterada:
este documento só contém propostas, para outro agente implementar.

> **Para o agente que vai implementar:** antes de começar, leia
> `docs/phase7-plan.md`, `docs/phase8-plan.md` e `docs/status.md` e risque
> daqui o que já foi tentado ou rejeitado lá (a análise foi feita "às
> cegas" em relação a esses planos). As estimativas de ganho abaixo são de
> ordem de grandeza, tiradas da leitura do código, e precisam ser confirmadas
> com as ferramentas de medição do próprio projeto (seção 2).

---

## 1. Contexto que importa para as decisões

### 1.1 Hardware e ambiente (inferidos do código e dos fixtures)

| Item | Valor | Fonte |
|---|---|---|
| GPU | NVIDIA RTX 2000 Ada Generation **Laptop** (AD107, 24 SMs, 8 GB) | `ui/tests/fixtures/run.json` |
| Banda de memória | ~256 GB/s (GDDR6 128 bits) | ficha técnica (ref. [9]) |
| L2 | 32 MB | ficha técnica (ref. [9]) |
| FP64 | 1/64 da FP32: ~0,1–0,2 TFLOPS (≈ 70–100 G DFMA/s, depende do limite de potência do notebook) | arquitetura Ada de consumo (ref. [10]) |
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
`needReference_`).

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

**11b. Atualizar a hierarquia uma vez por passo.** Ver P3a.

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
L2; o layout red-black é uma alternativa diferente.

**Ganho.** 1–3 ms/passo no r05t9 (9 iterações FCG/passo); proporcionalmente
mais com tolerância 1e-12.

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

---

### P16 — Mais FP32 onde é seguro (categoria B)

Seguindo o padrão `Fp32Kernel` (`UnstructuredMesh.hpp:20–40`), com validação
pelas métricas da poça de fusão:

* `dotInterpolate` de `divDevTau` (27 FMAs FP64 por face, ~0,35 ms) e a
  correção linearUpwind de U (gathers de 9 componentes por face): são termos
  explícitos de correção.
* `beamViscousDissipation` (produtos de tensores por célula).
* Divisões de `gaussGrad` (alternativa a P15).
* **Precondicionador DILU do T em FP32** (armazenamento e aritmética),
  mantendo o PBiCGStab em FP64 (mesma ideia do V-cycle FP32; refs. [7], [8]).
  Pequeno ganho aqui porque o T converge em 0–1 iteração.

Cada item atrás de um bit novo de `GPUFV_FP32_KERNELS`, validado com
`run_gpu_1ms.sh` + `compare_1ms.sh`.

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

---

### P18 — Ambiente (sem código)

* Notebook na tomada, plano de energia "máximo desempenho", painel NVIDIA
  "preferir desempenho máximo"; conferir clocks com `nvidia-smi -q -d CLOCK`
  durante a execução (o TGP do RTX 2000 Ada Laptop vai de 35 W a 140 W).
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

1. **Medir** (seção 2).
2. **Rápidos, bit a bit (1–2 dias):** P4, P5, P2a/2b, P7c/7d, P8
   (`assignValues`, negação embutida, `add`/`negate` em 1 lançamento),
   P9 (`sum(V)`, Courant combinados, `patchFlags_`), P14 (regex, memoização),
   P6 (se os vetores de correção forem zero).
3. **Médios, bit a bit:** P1 (se o passo 0 apontar latência), P3, P2c–2e,
   P7a/7b, P10, P11a–c.
4. **Grandes:** P12, P13, P11d, P15.
5. **Com validação física/decisão do usuário:** P16, P17.

Cada passo com A/B (`ab_melt.sh`), `run_gpu_melt.sh 200` para s/passo e
`run_all.sh` antes de commitar. A validação em GPU precisa rodar na máquina do
usuário (WSL2 com a RTX 2000 Ada), que tem `reference/EB_3D_coarse_melt`.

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
