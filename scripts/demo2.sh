# Короткие команды для демо ДЗ 2. Подключить в терминале:  source scripts/demo2.sh
#   new                 — новая сессия (по умолчанию тестовый репозиторий workspace/demo/tinylib)
#   say "текст"         — сообщение агенту: ответ, шаги, ожидающие действия, события безопасности
#   state               — состояние сессии: сообщения, действия, события безопасности
#   confirm N / reject N — подтвердить / отклонить действие №N
#   use <session_id>    — вернуться к существующей сессии (например, после перезапуска)
# Нужны curl и jq. Адрес сервиса: переменная API (по умолчанию http://127.0.0.1:8000).

API=${API:-http://127.0.0.1:8000}
DEMO_REPO=${DEMO_REPO:-$(pwd)/workspace/demo/tinylib}

new() {
  local body
  body=$(jq -n --arg r "${1:-$DEMO_REPO}" '{repo: $r}')
  S=$(curl -s -X POST "$API/sessions" -H 'Content-Type: application/json' -d "$body" | jq -r .session_id)
  echo "session_id: $S"
}

use() { S=$1; echo "session_id: $S"; }

say() {
  curl -s -X POST "$API/sessions/$S/messages" -H 'Content-Type: application/json' \
       -d "$(jq -n --arg t "$1" '{text: $t}')" |
    jq -r '(.answer // .detail), "",
           "Шаги: " + ([.steps[]? | "\(.tool):\(.status)"] | join(" → ")),
           "Ожидают подтверждения: " + ([.pending_actions[]? | "#\(.id) \(.tool) «\(.args.title // "")»"
                                          + (if .suspicious then " ⚠ suspicious" else "" end)] | join(", ") | if . == "" then "нет" else . end),
           (.security_events[]? | "⚠ \(.kind) [\(.tool)]: \(.detail)")'
}

state() {
  curl -s "$API/sessions/$S" |
    jq '{messages: [.messages[] | "\(.role): \(.text[:70] | gsub("\n"; " "))"],
         actions: [.actions[] | "#\(.id) \(.tool): \(.status)"],
         security_events: [.security_events[] | "\(.kind) [\(.tool)]"]}'
}

_decide() {
  local out code
  out=$(curl -s -w '\n%{http_code}' -X POST "$API/sessions/$S/actions/$2/$1")
  code=${out##*$'\n'}
  echo "HTTP $code"
  echo "${out%$'\n'*}" | jq '.action // . | {id, status, result, detail} | with_entries(select(.value != null))'
}
confirm() { _decide confirm "$1"; }
reject() { _decide reject "$1"; }
