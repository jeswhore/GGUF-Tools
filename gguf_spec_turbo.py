#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_spec_turbo.py — максимальное lossless-ускорение GGUF спекулятивным декодингом
с результатом в ОДНОМ выходном файле. Черновики наружу не выносятся: черновик —
это встроенный MTP-блок самой модели (llama.cpp `--spec-type draft-mtp`),
поверх подключается ngram-mod (спекуляция из контекста). Никаких -md, никаких
черновых файлов — выходной GGUF самодостаточен.

Пайплайн:
  1) lossless-чистка транка (движок gguf_fastlane: инородные блоки, zero-slim,
     F32->F16) — быстрее транк = быстрее проверка черновиков = выше прирост;
  2) активация встроенного MTP-черновика (движок gguf_mtp_pack: метаданные
     nextn_predict_layers/block_count/послойные массивы; при --donor — вживление
     MTP-блока байт-в-байт из исходного GGUF той же модели);
  3) верификация результата и готовая команда запуска (OUT-spec.cmd) с
     --spec-type draft-mtp,ngram-mod и ngram-параметрами под MoE/dense.

Команда:
  python gguf_spec_turbo.py input.gguf -o output.gguf
  python gguf_spec_turbo.py input.gguf -o output.gguf --donor original.gguf
  python gguf_spec_turbo.py input.gguf --report
  python gguf_spec_turbo.py --selftest
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf_fastlane as FL          # noqa: E402
import gguf_mtp_pack as MP          # noqa: E402
from gguf import GGUFValueType      # noqa: E402

FASTLANE = Path(__file__).resolve().parent / "gguf_fastlane.py"


def log(msg: str) -> None:
    print(f"[spec-turbo] {msg}")


def warn(msg: str) -> None:
    print(f"[spec-turbo] ПРЕДУПРЕЖДЕНИЕ: {msg}")


def die(msg: str, code: int = 1) -> None:
    print(f"[spec-turbo] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(code)


def place_file(src: str, dst: str) -> str:
    """Положить итоговый файл: мгновенная жёсткая ссылка, иначе копия."""
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
        return "жёсткая ссылка (файлы уже эквивалентны; при перезаписи входа меняется и выход)"
    except OSError:
        shutil.copyfile(src, dst)
        return "копия"


def probe_binary(binary: Optional[str]) -> Dict[str, bool]:
    flags = {"type": False, "mtp": False, "ngram": False}
    if not binary:
        return flags
    try:
        r = subprocess.run([binary, "--help"], capture_output=True, text=True,
                           timeout=60, errors="replace")
        text = (r.stdout or "") + (r.stderr or "")
        flags["type"] = "--spec-type" in text
        flags["mtp"] = "draft-mtp" in text
        flags["ngram"] = "--spec-ngram-mod-n-match" in text
    except Exception:
        pass
    return flags


def find_cli() -> Optional[str]:
    name = "llama-cli.exe" if os.name == "nt" else "llama-cli"
    w = shutil.which(name)
    if w:
        return w
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget.is_dir():
        for pkg in sorted(winget.glob("ggml.llamacpp*")):
            for cand in (pkg / name, pkg / "bin" / name):
                if cand.is_file():
                    return str(cand)
    return None


def build_cmd(binary: str, model: str, moe: bool, flags: Dict[str, bool],
              threads: int, server: bool) -> List[str]:
    cmd = [binary, "-m", model]
    if flags.get("type") and flags.get("mtp"):
        cmd += ["--spec-type", "draft-mtp,ngram-mod"]
        if flags.get("ngram"):
            match, nmin, nmax = MP.NGRAM_MOE if moe else MP.NGRAM_DENSE
            cmd += ["--spec-ngram-mod-n-match", str(match),
                    "--spec-ngram-mod-n-min", str(nmin),
                    "--spec-ngram-mod-n-max", str(nmax)]
    elif flags.get("type") and flags.get("ngram"):
        cmd += ["--spec-type", "ngram-mod"]
        match, nmin, nmax = MP.NGRAM_MOE if moe else MP.NGRAM_DENSE
        cmd += ["--spec-ngram-mod-n-match", str(match),
                "--spec-ngram-mod-n-min", str(nmin),
                "--spec-ngram-mod-n-max", str(nmax)]
        warn("draft-mtp не поддержан сборкой — включён только ngram-mod")
    else:
        warn("в сборке нет --spec-type — спекулятивный декодинг недоступен, "
             "обновите llama.cpp")
    cmd += ["-t", str(threads), "-tb", str(threads), "-fa", "on",
            "-c", "8192", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    if server:
        cmd += ["--mlock", "--host", "127.0.0.1:8080"]
    return cmd


def emit_cmd(model: str, moe: bool, threads: int, cmd_file: str) -> None:
    server = MP.find_server()
    cli = find_cli()
    f_server = probe_binary(server)
    f_cli = probe_binary(cli)
    log("поддержка спекуляции: llama-server "
        f"{f_server} | llama-cli {f_cli}")
    if not (f_server["type"] or f_cli["type"]):
        warn("спекулятивные флаги не найдены ни в одной сборке — файл всё равно "
             "корректен: без флагов работает как обычная модель")
    lines = ["@echo off",
             f"rem == спекулятивный запуск {os.path.basename(model)} =="]
    if server and f_server["type"]:
        lines.append("rem == сервер (рекомендуется) ==")
        lines.append(" ".join(f'"{c}"' if " " in c else c
                              for c in build_cmd(server, model, moe, f_server, threads, True)))
    if cli:
        lines.append("rem == CLI ==")
        lines.append(" ".join(f'"{c}"' if " " in c else c
                              for c in build_cmd(cli, model, moe, f_cli, threads, False)))
    Path(cmd_file).write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    log(f"команды запуска: {cmd_file}")


def need_clean(reader, tmap) -> bool:
    hp = FL.model_hparams(reader, tmap)
    if FL.synthetic_blocks(reader, tmap, hp):
        return True
    from gguf import GGMLQuantizationType as Q
    for t in tmap.values():
        if t.tensor_type == Q.TQ1_0:
            continue
        if FL.dequant_is_zero(t):
            return True
        if t.tensor_type == Q.F32 and FL.f32_to_f16_exact(t) is not None:
            return True
    return False


def run_clean(model: str, stage2: str, keep_foreign: bool) -> None:
    cmd = [sys.executable, str(FASTLANE), model, "-o", stage2]
    if not keep_foreign:
        cmd += ["--drop-dead-blocks"]
    log(f"стадия 1: lossless-чистка транка ({os.path.basename(model)})")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        die(f"стадия чистки завершилась с кодом {r.returncode}")


def verify_output(path: str, hp_arch: str, expect_nextn: Optional[int],
                  expect_bc: Optional[int]) -> None:
    r, tmap = FL.load(path)
    bc = FL.kv(r, f"{hp_arch}.block_count")
    nn = FL.kv(r, f"{hp_arch}.nextn_predict_layers")
    if expect_bc is not None and int(bc or -1) != int(expect_bc):
        die(f"верификация: block_count = {bc}, ожидалось {expect_bc}")
    if expect_nextn is not None and int(nn or -1) != int(expect_nextn):
        die(f"верификация: nextn_predict_layers = {nn}, ожидалось {expect_nextn}")
    mtp = [n for n in tmap if ".nextn." in n]
    if expect_nextn and not mtp:
        die("верификация: MTP-тензоры отсутствуют в выходном файле")
    log(f"верификация: block_count={bc}, nextn_predict_layers={nn}, "
        f"MTP-тензоров {len(mtp)} — OK")


def turbo(model: str, out: str, donor: Optional[str], keep_foreign: bool,
          threads: int) -> None:
    reader, tmap = FL.load(model)
    hp = FL.model_hparams(reader, tmap)
    dirty = need_clean(reader, tmap)
    stage2 = model
    tmp_files: List[str] = []

    if dirty:
        stage2 = out + ".clean.tmp"
        tmp_files.append(stage2)
        run_clean(model, stage2, keep_foreign)
    else:
        log("стадия 1: чистка не требуется — транк уже оптимален")

    r2, t2 = FL.load(stage2)
    state = MP.MtpState(r2, t2)
    log(f"стадия 2: MTP-состояние — {state.verdict}")
    moe = any(n.endswith("_exps") or "_exps." in n for n in t2)
    arch = state.arch

    if state.verdict == MP.VERDICT_MTP_ONLY:
        die("вход содержит только MTP-блок без транка — это черновик, не модель")
    if state.verdict == MP.VERDICT_NO_TENSORS and not donor:
        die(f"метаданные обещают MTP-блоки, которых нет; передайте исходный GGUF "
            f"той же модели через --donor")
    if state.verdict == MP.VERDICT_NO_MTP and not donor:
        warn("в модели нет встроенного MTP-блока — максимум достижим ngram-mod "
             "(спекуляция из контекста, lossless); для draft-mtp передайте --donor")
        how = place_file(stage2, out)
        log(f"выход: {out} ({how}); спекуляция: только ngram-mod")
        emit_cmd(out, moe, threads, re.sub(r"\.gguf$", "", out, flags=re.I) + "-spec.cmd")
        cleanup(tmp_files, stage2)
        return
    if state.verdict == MP.VERDICT_ALREADY and not donor:
        how = place_file(stage2, out)
        log(f"стадия 2: MTP уже активирован — {how}")
        expect_nextn, expect_bc = state.nextn_val, state.bc
    else:
        tmp = out + ".pack.tmp"
        tmp_files.append(tmp)
        log(f"стадия 2: активация/вживление MTP (донор: {donor or 'нет'})")
        MP.pack(stage2, tmp, donor, force=True, cmd_file=None, threads=None)
        os.replace(tmp, out)
        r3, t3 = FL.load(out)
        st3 = MP.MtpState(r3, t3)
        expect_nextn, expect_bc = st3.nextn_val, st3.bc
        log(f"стадия 2: готово — nextn_predict_layers={expect_nextn}, "
            f"block_count={expect_bc}")
    tmp_files = [f for f in tmp_files if os.path.abspath(f) != os.path.abspath(out)]

    verify_output(out, arch, expect_nextn, expect_bc)
    cleanup(tmp_files, stage2)
    del reader, tmap, r2, t2, state
    emit_cmd(out, moe, threads, re.sub(r"\.gguf$", "", out, flags=re.I) + "-spec.cmd")
    log(f"ИТОГ: {out} — один самодостаточный GGUF; спекуляция: "
        f"draft-mtp (встроенный блок) + ngram-mod")


def cleanup(tmp_files: List[str], stage2: str) -> None:
    for f in tmp_files:
        try:
            if os.path.exists(f):
                os.remove(f)
        except OSError:
            warn(f"не удалось удалить временный файл {f}")


def selftest() -> None:
    import tempfile
    log("selftest: синтетический пайплайн")
    with tempfile.TemporaryDirectory(prefix="spec-turbo-", ignore_cleanup_errors=True) as tmp:
        src = os.path.join(tmp, "in.gguf")
        out = os.path.join(tmp, "out.gguf")
        MP.make_test_gguf(src, "mtpack", n_trunk=4, block_count=4, mtp_at=4)
        turbo(src, out, None, keep_foreign=False, threads=2)
        r, tmap = FL.load(out)
        nn = FL.kv(r, "mtpack.nextn_predict_layers")
        bc = FL.kv(r, "mtpack.block_count")
        assert int(nn) == 1 and int(bc) == 5, f"selftest: nextn={nn} bc={bc}"
        assert any(".nextn." in n for n in tmap), "selftest: нет MTP-тензоров"
        assert os.path.isfile(str(Path(out).with_suffix("")) + "-spec.cmd"), \
            "selftest: cmd не записан"
        log("selftest: OK (nextn=1, block_count=5, MTP-тензоры на месте, cmd записан)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Максимальное lossless-ускорение GGUF спекулятивным декодингом "
                    "(draft-mtp + ngram-mod) с результатом в одном файле")
    ap.add_argument("model", nargs="?", help="входной GGUF")
    ap.add_argument("-o", "--output", help="выходной GGUF (по умолчанию <модель>-turbo.gguf)")
    ap.add_argument("--donor", help="исходный GGUF той же модели со встроенным MTP-блоком "
                                    "(если во входном его нет)")
    ap.add_argument("--keep-foreign-blocks", action="store_true",
                    help="не удалять инородные блоки при чистке транка")
    ap.add_argument("--report", action="store_true", help="только диагностика, без записи")
    ap.add_argument("--selftest", action="store_true", help="самотест пайплайна")
    ap.add_argument("-t", "--threads", type=int, help="потоки для команды запуска")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.model:
        die("укажите входной GGUF (или --selftest)")
    out = args.output or re.sub(r"\.gguf$", "", args.model, flags=re.I) + "-turbo.gguf"
    if os.path.abspath(out) == os.path.abspath(args.model):
        die("выход не может совпадать со входом")
    threads = args.threads or max(1, (os.cpu_count() or 8) // 2)

    if args.report:
        reader, tmap = FL.load(args.model)
        rep = FL.analyze(reader, tmap, FL.model_hparams(reader, tmap), set())
        FL.print_report(rep, FL.model_hparams(reader, tmap), args.model)
        state = MP.MtpState(reader, tmap)
        for line in state.summary_lines():
            log(line)
        return

    turbo(args.model, out, args.donor, args.keep_foreign_blocks, threads)


if __name__ == "__main__":
    main()
