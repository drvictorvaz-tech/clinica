"""Dental IA Pro - assinatura via Asaas: 7 dias gratis, depois R$ 267/mes. Acesso so enquanto houver pagamento aprovado."""
import os, re, time, hmac
from collections import defaultdict
from datetime import date, timedelta
import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router_asaas = APIRouter(prefix="/piloto", tags=["dental-ia-pro-assinatura"])
VALOR = 267.00
_hits = defaultdict(list)


def _limite(request: Request, rota: str, maximo: int, janela: int = 3600):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "x")).split(",")[0].strip()
    k = f"{rota}:{ip}"
    agora = time.time()
    _hits[k] = [t for t in _hits[k] if agora - t < janela]
    if len(_hits[k]) >= maximo:
        raise HTTPException(429, "Muitas tentativas. Tente novamente mais tarde.")
    _hits[k].append(agora)


def _db():
    from supabase import create_client
    url, key = os.environ.get("SUPABASE_URL", ""), os.environ.get("SUPABASE_KEY", "")
    if not url or not key:
        raise HTTPException(503, "Servico indisponivel.")
    return create_client(url, key)


def _asaas(metodo: str, caminho: str, corpo: dict | None = None):
    chave = os.environ.get("ASAAS_API_KEY", "")
    if not chave:
        raise HTTPException(503, "Assinatura ainda nao disponivel.")
    base = os.environ.get("ASAAS_BASE", "https://api-sandbox.asaas.com/v3")
    r = httpx.request(metodo, base + caminho, json=corpo, timeout=30,
                      headers={"access_token": chave, "User-Agent": "DentalIAPro/1.0", "Content-Type": "application/json"})
    if r.status_code >= 300:
        print(f"[asaas] {metodo} {caminho} -> {r.status_code}: {r.text[:300]}")
        raise HTTPException(502, "Nao foi possivel concluir agora. Tente novamente.")
    return r.json()


class AssinarIn(BaseModel):
    nome: str
    email: str
    whatsapp: str
    cpf_cnpj: str
    consentimento: bool = False


@router_asaas.post("/assinar")
def assinar(p: AssinarIn, request: Request):
    _limite(request, "assinar", 5)
    if not p.consentimento:
        raise HTTPException(400, "E preciso aceitar os termos.")
    doc = re.sub(r"\D", "", p.cpf_cnpj)
    if len(doc) not in (11, 14) or len(p.nome.strip()) < 3 or "@" not in p.email:
        raise HTTPException(400, "Confira os dados informados.")
    db = _db()
    cli = _asaas("POST", "/customers", {"name": p.nome.strip()[:100], "email": p.email.strip()[:150],
                 "mobilePhone": re.sub(r"\D", "", p.whatsapp)[:13], "cpfCnpj": doc, "notificationDisabled": False})
    prim = (date.today() + timedelta(days=8)).isoformat()
    sub = _asaas("POST", "/subscriptions", {"customer": cli["id"], "billingType": "UNDEFINED", "value": VALOR,
                 "nextDueDate": prim, "cycle": "MONTHLY", "description": "Dental IA Pro - assinatura mensal (7 dias gratis)"})
    try:
        r = db.table("piloto_dentistas").insert({"nome": p.nome.strip()[:100], "whatsapp": p.whatsapp[:30], "email": p.email.strip()[:150],
                                                 "cpf_cnpj_ultimos": doc[-4:], "asaas_customer_id": cli["id"],
                                                 "asaas_subscription_id": sub["id"]}).execute().data[0]
    except Exception:
        raise HTTPException(500, "Nao foi possivel criar o acesso. Fale com a clinica.")
    return {"ok": True, "slug": r["slug"], "token_painel": r["token_painel"], "primeira_cobranca": prim}


@router_asaas.post("/asaas/webhook")
async def webhook(request: Request):
    esperado = os.environ.get("ASAAS_WEBHOOK_TOKEN", "")
    recebido = request.headers.get("asaas-access-token", "")
    if not esperado or not hmac.compare_digest(esperado, recebido):
        raise HTTPException(401, "Nao autorizado.")
    d = await request.json()
    ev = d.get("event", "")
    pag = d.get("payment") or {}
    if ev not in ("PAYMENT_CONFIRMED", "PAYMENT_RECEIVED") or pag.get("status") not in ("CONFIRMED", "RECEIVED", "RECEIVED_IN_CASH"):
        return {"ok": True, "ignorado": True}
    eid = f"{ev}:{pag.get('id','')}"
    db = _db()
    try:
        db.table("piloto_pagamentos_eventos").insert({"evento_id": eid}).execute()
    except Exception:
        return {"ok": True, "repetido": True}
    db.rpc("piloto_pagamento_confirmar", {"p_subscription": pag.get("subscription"), "p_customer": pag.get("customer"), "p_dias": 33}).execute()
    return {"ok": True}
