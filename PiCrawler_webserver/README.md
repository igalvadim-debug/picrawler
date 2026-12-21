# PiCrawler Web Server

Робот-паук PiCrawler управляется с телефона или компьютера через веб-страницу,
которую отдаёт сам Raspberry Pi.

## Что умеет

- Живое видео с камеры (MJPEG) и спящий режим камеры без зрителей (`camera_sleep_s`)
- Езда по D-Pad в 8 направлениях, едет до команды «Стоп»
- Действия: танец, волна, отжимание, взгляд вверх/вниз, поджать задние лапы
- Голосовой ввод с микрофона телефона (GigaAM-v4, русский язык) и текстовый ввод
- Ответы через LLM (local → Vercel → DeepSeek) и озвучка Piper
- Музыка из папки `examples/musics` (плеер `ffplay`), громкость, повтор
- Заряд аккумулятора в процентах и вольтах
- Выключение Raspberry Pi кнопкой на странице
- Приветствие ребёнка по камере: распознавание по фото (LBPH) или по возрасту (ONNX)

## Файлы

| Файл | Назначение |
| --- | --- |
| `web_main.py` | основной процесс: сервоприводы, камера, GigaAM, LLM, TTS, очередь действий |
| `server.py` | Flask-сервер: видео, команды, музыка, статус, вход по паролю; `CameraFeed` |
| `face_id.py` | распознавание лица по фото и оценка возраста |
| `index.html` | страница управления (телефон/ПК) |
| `make_cert.sh` | самоподписанный TLS-сертификат (нужен для микрофона на телефоне) |
| `make_icons.py` | иконки для домашнего экрана (`icon-192.png`, `icon-512.png`) |
| `mode.sh` | переключение режимов `web` / `voice` / `status` |
| `picrawler-web.service` | systemd-юнит веб-режима |
| `config.example.json` | пример настроек; скопировать в `config.json` и задать пароль |
| `requirements.txt` | нужные Python-пакеты |

## Установка на Pi

Файлы кладутся в `/home/pi/picrawler/examples/web/`.

```bash
cd /home/pi/picrawler/examples/web
cp config.example.json config.json          # задать свой пароль!
./make_cert.sh 192.168.x.x                  # IP Raspberry Pi в вашей сети
python3 make_icons.py
sudo cp picrawler-web.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable picrawler-web
./mode.sh web
```

Страница: `https://<IP-Пи>:8443` (сертификат самоподписанный, принять в браузере).
HTTP-порт 8080 перенаправляет на HTTPS. Вход: логин и пароль из `config.json`.

## Настройки и секреты

- `config.json`: пользователь, пароль, порты, fps, качество JPEG, `camera_sleep_s`.
  Пароль можно задать переменной окружения `PICRAWLER_WEB_PASSWORD`.
  Файл в `.gitignore`, в репозиторий не попадает.
- Ключи LLM: файл `examples/secret.py` (`LOCAL_API_KEY`, `VERCEL_API_KEY`,
  `DEEPSEEK_API_KEY`) или одноимённые переменные окружения. В репозиторий не попадает.
- `examples/llm_chain.py` должен быть на Pi рядом с `examples/`.
- `certs/`: приватный ключ и сертификат создаются на месте, в репозиторий не попадают.

## Дополнительные данные на Pi (не в репозитории)

- `examples/musics/*.mp3` — музыка для плеера и танца (свои файлы, не выкладывать)
- `examples/models/age_googlenet.onnx` — модель оценки возраста (ONNX Model Zoo)
- `examples/faces/kirill/*.jpg` — фото для распознавания (если фото нет, ребёнок
  определяется по оценке возраста)
- `/home/pi/gigaam/` — GigaAM-v4 ONNX и `transcribe.py`

## Режимы

Одновременно камера и сервоприводы могут быть только у одного сервиса:
`picrawler-web` (веб) или `picrawler-voice` (голос по кнопке). При старте
`picrawler-web` сам останавливает `picrawler-voice` (`Conflicts=`).
