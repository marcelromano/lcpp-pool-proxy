"""t2734/P2 — TurboQuant: rotacao de Haar, codebook de Lloyd-Max e o codec por vetor.

O que estes testes fixam (o resto e' o gate medido em `work/t2734/relatorio.md`):

* a rotacao e' **ortogonal** e **deterministica** por `(seed, dim, purpose)` — sem isso dois
  processos gravariam bytes frios diferentes para o mesmo vetor (o requisito do brief);
* as tabelas de codebook do pacote sao as do original (`turboquant_math.py`, Apache-2.0) e
  nao mexem sem alguem perceber (sha256 do conteudo congelado);
* o NMSE por bits cai na faixa esperada (a do artigo/do original), com folga para o ruido de
  amostra: 3 bits ~0,034; 4 bits ~0,009; 5 bits ~0,0025;
* o caminho em lote (numpy, usado na bancada) e o caminho puro (pool-proxy de producao)
  produzem **os mesmos bytes**.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import struct

import pytest

from pool_proxy import turboquant as tq
from pool_proxy.turboquant_tables import CODEBOOKS, FROZEN_DIMS

DIM = 128


def _vecs(n: int, dim: int = DIM, seed: int = 11):
    rnd = random.Random(seed)
    return [[rnd.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n)]


def _nmse(a, b) -> float:
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(x * x for x in a)
    return num / den if den else 0.0


# ------------------------------------------------------------------ rotacao
def test_rotacao_e_ortogonal():
    rot = tq.haar_rotation(DIM, 0, tq.PURPOSE_ROTATION)
    assert len(rot) == DIM and len(rot[0]) == DIM
    pior = 0.0
    for i in range(DIM):
        for j in range(i, DIM):
            ponto = sum(rot[i][k] * rot[j][k] for k in range(DIM))
            alvo = 1.0 if i == j else 0.0
            pior = max(pior, abs(ponto - alvo))
    assert pior < 1e-12, pior


def test_rotacao_deterministica_entre_chamadas_e_processos():
    """Mesma matriz depois de limpar o cache (o que um processo novo faz) — bytes iguais."""
    primeira = tq.haar_rotation(DIM, 5, 0)
    tq.haar_rotation.cache_clear()
    segunda = tq.haar_rotation(DIM, 5, 0)
    assert primeira == segunda
    assert hashlib.sha256(json.dumps(primeira).encode()).hexdigest() == \
        hashlib.sha256(json.dumps(segunda).encode()).hexdigest()


def test_rotacao_muda_com_a_semente_e_continua_ortogonal():
    a = tq.haar_rotation(DIM, 0, 0)
    b = tq.haar_rotation(DIM, 1, 0)
    assert a != b
    assert abs(sum(x * x for x in b[0]) - 1.0) < 1e-12


def test_girar_e_destruir_o_outlier_de_canal():
    """A promessa do TurboQuant: depois do giro nenhuma coordenada concentra a energia."""
    rot = tq.haar_rotation(DIM, 0, 0)
    entrada = [0.0] * DIM
    entrada[7] = 100.0                       # outlier puro num canal so'
    girado = tq.rotate(entrada, rot)
    maior = max(abs(x) for x in girado)
    assert maior < 100.0 * 4.0 / math.sqrt(DIM), maior


# ------------------------------------------------------------------ codebook
def test_codebook_congelado_tem_a_forma_do_original():
    for dim, bits in sorted(CODEBOOKS):
        centroides, limiares = CODEBOOKS[(dim, bits)]
        assert len(centroides) == 1 << bits
        assert len(limiares) == (1 << bits) - 1
        assert list(centroides) == sorted(centroides)
        # simetria exata (os kernels do TRT-LLM dependem dela e o codec tambem)
        assert max(abs(a + b) for a, b in zip(centroides, reversed(centroides))) < 1e-12
        for i, limiar in enumerate(limiares):
            assert abs(limiar - 0.5 * (centroides[i] + centroides[i + 1])) < 1e-12
    assert FROZEN_DIMS == (64, 128)


def test_codebook_congelado_nao_muda_sem_alguem_ver():
    """Regressao: as tabelas sao geradas por ferramenta; mudar sem revisar e' bug."""
    corpo = json.dumps({f"{d}/{b}": [list(c), list(t)]
                        for (d, b), (c, t) in sorted(CODEBOOKS.items())},
                       sort_keys=True)
    assert hashlib.sha256(corpo.encode()).hexdigest() == (
        "c325bcfa37a3fdbbcec8a5de63fceffd41075176f090ef0805642f678554359e")


def test_dim_sem_codebook_recusa():
    with pytest.raises(tq.TurboQuantError, match="codebook congelado"):
        tq.codebook(96, 3)
    with pytest.raises(tq.TurboQuantError, match="bits"):
        tq.VectorCodec(DIM, 9)


# ------------------------------------------------------------------ codec
def test_bf16_ida_e_volta():
    for valor in (0.0, 1.0, -1.0, 1234.5, 1e-8, 3.3e38):
        assert abs(tq.bf16_round(valor) - valor) <= abs(valor) * 2 ** -8 + 1e-30
    # BF16 tem o MESMO expoente do float32 (nao e' fp16): 3,4e38 ja' estoura o maior BF16
    # (3,3895e38) e vira inf — e' o comportamento certo, nao um bug de arredondamento.
    assert tq.bf16_round(3.4e38) == float("inf")
    assert tq.bf16_value(tq.bf16_bits(1.0)) == 1.0
    # -0.0 e' preservado no bit de sinal (a norma nunca e' negativa, mas o helper tambem serve
    # para conferir o formato)
    assert tq.bf16_bits(0.0) == 0


@pytest.mark.parametrize("bits,limite", [(2, 0.16), (3, 0.05), (4, 0.015), (5, 0.006)])
def test_nmse_por_bits(bits, limite):
    codec = tq.VectorCodec(DIM, bits)
    vetores = _vecs(40)
    media = sum(_nmse(v, codec.decode(codec.encode(v))) for v in vetores) / len(vetores)
    assert media < limite, (bits, media)
    # e o erro nunca e' absurdo num vetor isolado
    assert max(_nmse(v, codec.decode(codec.encode(v))) for v in vetores) < limite * 3


def test_nmse_cai_com_os_bits():
    vetores = _vecs(20)
    medias = []
    for bits in (2, 3, 4, 5):
        codec = tq.VectorCodec(DIM, bits)
        medias.append(sum(_nmse(v, codec.decode(codec.encode(v))) for v in vetores)
                      / len(vetores))
    assert medias == sorted(medias, reverse=True), medias


def test_stride_e_o_esperado():
    """4 bits x 128 valores = 64 B de codigos + 2 B de escala BF16 por vetor."""
    assert tq.VectorCodec(DIM, 4).stride == 66
    assert tq.VectorCodec(DIM, 3).stride == 50
    assert tq.VectorCodec(DIM, 2).stride == 34
    assert tq.VectorCodec(DIM, 5).stride == 82


def test_vetor_nulo_nao_quebra():
    codec = tq.VectorCodec(DIM, 4)
    buf = codec.encode([0.0] * DIM)
    assert len(buf) == codec.stride
    assert codec.decode(buf) == [0.0] * DIM


def test_buffer_curto_recusa():
    codec = tq.VectorCodec(DIM, 4)
    with pytest.raises(tq.TurboQuantError, match="buffer curto"):
        codec.decode(b"\0" * (codec.stride - 1))


def test_numpy_e_python_concordam():
    """O caminho vetorizado (bancada) grava os MESMOS bytes do caminho puro (producao)."""
    np = pytest.importorskip("numpy")
    vetores = _vecs(9)
    for bits in (2, 3, 4, 5):
        codec = tq.VectorCodec(DIM, bits)
        puro = b"".join(codec.encode(v) for v in vetores)
        lote = codec.encode_many(np.asarray(vetores, dtype=np.float64))
        assert puro == lote, bits
        d_puro = [codec.decode(puro, i * codec.stride) for i in range(len(vetores))]
        d_lote = codec.decode_many(lote, len(vetores))
        for a, b in zip(d_puro, d_lote):
            assert max(abs(x - y) for x, y in zip(a, b)) < 1e-12


def test_encode_recusa_vetor_do_tamanho_errado():
    codec = tq.VectorCodec(DIM, 4)
    with pytest.raises(tq.TurboQuantError, match="esperado"):
        codec.encode([1.0, 2.0, 3.0])
