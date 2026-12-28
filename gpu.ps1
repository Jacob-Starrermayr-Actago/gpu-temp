# Steuert den GPU-Server bei UpCloud. Beispiele stehen in der README.
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('start', 'up', 'setup', 'bench', 'serve', 'rerank', 'rerank-test', 'muse', 'ocr', 'stt', 'llm', 'stack', 'gateway', 'embed', 'embed-test', 'check', 'logs', 'watch', 'resume', 'tunnel', 'ssh', 'extend', 'status', 'down')]
    [string]$Command,
    [Parameter(Position = 1)]
    [ValidateSet('bf16', 'fp8', 'nvfp4', 'nvfp4-ds', 'nvfp4-4b')]
    [string]$Variant = 'nvfp4-ds',
    [string]$File,
    [ValidateSet('nemotron', 'qwen3', 'qwen3-recht', 'qwen3-4b')]
    [string[]]$Reranker,
    [ValidateRange(0.01, 1)]
    [double]$Share = 1,
    [switch]$OnDemand,
    [switch]$OrOnDemand,
    [switch]$Force,
    [int]$Hours = 4,
    [ValidateRange(100, 4096)]
    [int]$DiskGB = 100,  # 200 fuer den ganzen Stack
    [int]$WaitMinutes = 60
)
$ErrorActionPreference = 'Stop'
$Name = 'gpu1'
$Zone = 'fi-hel2'
$Template = 'Ubuntu Server 24.04 LTS (with NVIDIA drivers & CUDA)'
$Key = if ($env:GPU_SSH_KEY) { $env:GPU_SSH_KEY } else { "$HOME\.ssh\id_ed25519" }
$KnownHosts = "$PSScriptRoot\.known_hosts"
$DeadlineFile = "$PSScriptRoot\.deadline"
$KeyFile = "$PSScriptRoot\.litellm.env"
$LogClone = "$PSScriptRoot\logs\repo"
$SshOpts = @('-i', $Key, '-o', 'StrictHostKeyChecking=accept-new', '-o', "UserKnownHostsFile=$KnownHosts",
    '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=30')

$Upctl = (Get-Command upctl -ErrorAction SilentlyContinue).Source
if (-not $Upctl) { $Upctl = "$env:LOCALAPPDATA\Programs\upctl\upctl.exe" }

# Protokoll auf diesem Rechner: wann welcher Befehl lief und woran er gescheitert ist.
function Write-Event([string]$Text) {
    New-Item -ItemType Directory -Force "$PSScriptRoot\logs" | Out-Null
    $line = "$(Get-Date -Format 'yyyy-MM-ddTHH:mm:sszzz') $Command $Text"
    foreach ($try in 1..10) {  # "watch" schreibt nebenher in dieselbe Datei
        try { $line | Out-File "$PSScriptRoot\logs\gpu-ps1.log" -Append -Encoding utf8; return } catch { Start-Sleep -Milliseconds 100 }
    }
}
trap { Write-Event "FEHLER: $_"; break }

function Invoke-Upctl {
    & $Upctl @args
    if ($LASTEXITCODE -ne 0) { throw "upctl $($args -join ' ') ist fehlgeschlagen" }
}

function Get-GpuServer {
    $list = (Invoke-Upctl server list -o json | Out-String | ConvertFrom-Json).servers
    $list | Where-Object { $_.title -eq $Name } | Select-Object -First 1
}

function Get-ServerIp($server) {
    $detail = Invoke-Upctl server show $server.uuid -o json | Out-String | ConvertFrom-Json
    $ip = $detail.networking.interfaces | Where-Object { $_.type -eq 'public' } |
        ForEach-Object { $_.ip_addresses } | Where-Object { $_.family -eq 'IPv4' } | Select-Object -First 1
    if (-not $ip) { throw 'Keine oeffentliche IPv4 gefunden' }
    $ip.address
}

function Get-PublicIp {
    $server = Get-GpuServer
    if (-not $server) { throw "Server $Name existiert nicht. Erst: .\gpu.ps1 up" }
    if ($server.state -ne 'started') { throw "Server $Name ist '$($server.state)'. Ursache: .\gpu.ps1 check, weiter: .\gpu.ps1 resume" }
    Get-ServerIp $server
}

# Alle, die auf den Server duerfen: der eigene Schluessel und jede Datei in ssh-keys\ (z. B. ssh-keys\JAST.pub).
function Get-SshKeys {
    $files = @("$Key.pub") + @(Get-ChildItem "$PSScriptRoot\ssh-keys\*.pub" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
    $lines = foreach ($f in $files) {
        foreach ($line in (Get-Content $f | Where-Object { $_.Trim() })) {
            if ($line -notmatch '^(ssh-ed25519|ssh-rsa|ecdsa-\S+|sk-\S+) AAAA') { throw "$f ist kein oeffentlicher SSH-Schluessel" }
            $line.Trim()
        }
    }
    $lines | Select-Object -Unique
}

# -n: Ohne Fenster (watch) wartet ssh unter Windows sonst manchmal ewig auf Eingaben, obwohl der Befehl fertig ist.
function Invoke-Remote([string]$Ip, [string]$Script) {
    & ssh -n @SshOpts "root@$Ip" $Script
    if ($LASTEXITCODE -eq 255) { throw 'Verbindung zum Server verloren. Ursache: .\gpu.ps1 check' }
    if ($LASTEXITCODE -ne 0) { throw "Befehl auf dem Server fehlgeschlagen: $Script" }
}

# Merkt sich lokal, wann die Notbremse greift. So laesst sie sich von einer Spot-Rueckholung unterscheiden.
function Save-Deadline { (Get-Date).AddHours($Hours).ToString('o') | Out-File $DeadlineFile -Encoding ascii }

# Holt alle Logs vom Server nach logs\<Zeit>\
function Save-Logs([string]$Ip) {
    $target = "$PSScriptRoot\logs\$(Get-Date -Format yyyyMMdd-HHmmss)"
    Invoke-Remote $Ip '/opt/stack/server/logs.sh'
    New-Item -ItemType Directory -Force $target | Out-Null
    & scp @SshOpts -q "root@${Ip}:/opt/logs.tar.gz" "$target.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw 'Logs konnten nicht uebertragen werden' }
    & "$env:SystemRoot\System32\tar.exe" -xzf "$target.tar.gz" -C $target
    if ($LASTEXITCODE -ne 0) { throw "Logs konnten nicht entpackt werden: $target.tar.gz" }
    Remove-Item "$target.tar.gz"
    "Logs: $target"
}

function Invoke-Tool([string]$Exe) {
    & $Exe @args
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($args -join ' ') ist fehlgeschlagen" }
}

# Eigener Klon dieses Repos fuer die PRs, damit der Arbeitsordner unberuehrt bleibt. Liefert die Adresse des Repos.
function Get-LogRepo {
    $url = Invoke-Tool git -C $PSScriptRoot remote get-url origin
    $user = Invoke-Tool gh api user | Out-String | ConvertFrom-Json  # scheitert hier, falls gh nicht angemeldet ist
    if (-not (Test-Path "$LogClone\.git")) {
        Invoke-Tool git clone -q --depth 1 -c core.autocrlf=false $url $LogClone
        Invoke-Tool git -C $LogClone config user.name $user.login
        Invoke-Tool git -C $LogClone config user.email "$($user.id)+$($user.login)@users.noreply.github.com"
    }
    $url
}

# Erstellt fuer jeden abgeschlossenen Lauf, der noch keinen hat, einen PR mit Bericht und Logs.
# -Final nimmt auch den Lauf mit, nach dem noch keine 5 Minuten Ruhe war.
function Send-Reports([switch]$Final) {
    $lock = New-Object Threading.Mutex($false, 'gpu-temp-bericht')  # watch und down sollen nicht denselben Lauf melden
    try { [void]$lock.WaitOne() } catch [Threading.AbandonedMutexException] { }
    try {
        $ip = Get-PublicIp
        $flag = if ($Final) { '--final' }
        while ($true) {
            $line = & ssh -n @SshOpts -o BatchMode=yes "root@$ip" "/opt/stack/server/report.py $flag"
            if ($LASTEXITCODE -ne 0) { throw 'Bericht konnte auf dem Server nicht erstellt werden' }
            if (-not $line) { return }
            $run = $line | Select-Object -Last 1 | ConvertFrom-Json
            $repo = Get-LogRepo
            $branch = "lauf-$($run.name)"
            $url = Invoke-Tool gh pr list --repo $repo --head $branch --state all --json url --jq '.[].url'
            if (-not $url) {
                $target = "$LogClone\laeufe\$($run.name)"
                Invoke-Tool git -C $LogClone fetch -q --depth 1 origin main
                Invoke-Tool git -C $LogClone checkout -q -f -B $branch FETCH_HEAD
                New-Item -ItemType Directory -Force $target | Out-Null
                Invoke-Tool scp @SshOpts -q "root@${ip}:/opt/bericht.tar.gz" "$LogClone\.git\bericht.tar.gz"
                Invoke-Tool "$env:SystemRoot\System32\tar.exe" -xzf "$LogClone\.git\bericht.tar.gz" -C $target
                Invoke-Tool git -C $LogClone add laeufe
                Invoke-Tool git -C $LogClone commit -q -m $run.titel
                Invoke-Tool git -C $LogClone push -q -f origin $branch
                $url = Invoke-Tool gh pr create --repo $repo --base main --head $branch --title $run.titel --body-file "$target\bericht.md"
            }
            Invoke-Remote $ip "/opt/stack/server/report.py --fertig $($run.bis)"
            Write-Event "PR: $url"
            "PR mit Logs: $url"
        }
    } finally { $lock.ReleaseMutex(); $lock.Dispose() }
}

# Startet "watch" unsichtbar im Hintergrund. Laeuft schon einer, beendet sich der neue von selbst.
function Start-Watcher {
    Start-Process powershell.exe -WindowStyle Hidden -ArgumentList '-NoProfile', '-File', "`"$PSCommandPath`"", 'watch'
}

function Show-Check {
    $sshOk = $false
    foreach ($try in 1..9) {
        $server = Get-GpuServer
        if (-not $server) { 'ERGEBNIS: Der Server existiert nicht (mehr).'; return }
        if ($server.state -eq 'stopped') { break }
        if ($server.state -eq 'started') {
            $ip = Get-ServerIp $server
            & ssh -n @SshOpts -o BatchMode=yes "root@$ip" 'true'
            if ($LASTEXITCODE -eq 0) { $sshOk = $true; break }
        }
        # Beim Herunterfahren meldet die API kurz noch den alten Zustand, deshalb bis zu 90 Sekunden warten.
        "Server ist '$($server.state)', aber nicht erreichbar. Pruefe weiter ($try/9) ..."
        Start-Sleep -Seconds 10
    }
    if ($sshOk) { Invoke-Remote $ip '/opt/stack/server/check.sh'; return }
    if ($server.state -ne 'stopped') {
        "URSACHE: Server ist laut UpCloud '$($server.state)', reagiert aber nicht. Das ist keine Spot-Rueckholung,"
        'sondern ein haengendes Betriebssystem oder ein Netzproblem.'
        "NAECHSTER SCHRITT: upctl server restart $Name --stop-type hard"
        return
    }
    $deadline = if (Test-Path $DeadlineFile) { [datetime](Get-Content $DeadlineFile -TotalCount 1) }
    if ($deadline -and (Get-Date) -ge $deadline) {
        "URSACHE: Server ist aus, wahrscheinlich durch die Notbremse (war gestellt auf $($deadline.ToString('dd.MM. HH:mm')))."
    } elseif ($server.plan -like '*SPOT*') {
        'URSACHE: Server ist aus, und die Notbremse war noch nicht faellig. UpCloud hat die Spot-GPU zurueckgeholt,'
        'ausser jemand hat den Server selbst gestoppt.'
    } else {
        'URSACHE: Server ist aus, obwohl er kein Spot ist und die Notbremse noch nicht faellig war. Im UpCloud-Panel nachsehen.'
    }
    'Die Disk ist noch da und kostet weiter.'
    'NAECHSTER SCHRITT: .\gpu.ps1 resume, danach denselben Befehl nochmal starten'
}

Write-Event 'gestartet'
switch ($Command) {
    'start' {
        # Alles in einem: mieten, einrichten, Darkstar starten, Zugang oeffnen. Kann bei Abbruch wiederholt werden.
        $server = Get-GpuServer
        if (-not $server) { & $PSCommandPath up -OnDemand:$OnDemand -OrOnDemand:$OrOnDemand -WaitMinutes $WaitMinutes -DiskGB $DiskGB }
        elseif ($server.state -ne 'started') { & $PSCommandPath resume -Hours $Hours }
        & $PSCommandPath setup -Hours $Hours
        & $PSCommandPath serve $Variant
        & $PSCommandPath gateway
    }
    'up' {
        if (Get-GpuServer) { throw "$Name laeuft oder existiert schon. Siehe: .\gpu.ps1 status" }
        "PRs mit Logs gehen an: $(Get-LogRepo)"  # vor dem Mieten, damit eine fehlende GitHub-Anmeldung nichts kostet
        $plans = @('GPU-SPOT-16xCPU-80GB-1xRTXPRO6000', 'GPU-16xCPU-80GB-1xRTXPRO6000')
        if ($OnDemand) { $plans = $plans[1..1] } elseif (-not $OrOnDemand) { $plans = $plans[0..0] }
        $keyArgs = Get-SshKeys | ForEach-Object { '--ssh-keys', (($_ -split '\s+')[0..1] -join ' ') }
        Remove-Item $KnownHosts, $DeadlineFile -ErrorAction SilentlyContinue
        $until = (Get-Date).AddMinutes($WaitMinutes)
        :warten while ($true) {
            foreach ($plan in $plans) {
                $ErrorActionPreference = 'Continue'  # upctl schreibt auch seinen Fortschritt nach stderr
                $out = (& $Upctl server create --title $Name --hostname $Name --zone $Zone --plan $plan --os $Template `
                    --os-storage-size $DiskGB @keyArgs --wait 2>&1 | ForEach-Object { "$_" }) -join "`n"
                $code = $LASTEXITCODE
                $ErrorActionPreference = 'Stop'
                if ($code -eq 0) { Write-Event "gemietet: $plan"; "Gemietet: $plan"; break warten }
                if ($out -notmatch 'SERVER_RESOURCES_UNAVAILABLE') { throw "Mieten fehlgeschlagen: $out" }
                "$(Get-Date -Format HH:mm) Nicht frei: $plan"
            }
            if ((Get-Date) -ge $until) { throw "Seit $WaitMinutes Minuten keine Karte frei. Es wurde nichts gemietet." }
            Start-Sleep -Seconds 60
        }
        "Laeuft. Weiter mit: .\gpu.ps1 setup"
    }
    'setup' {
        if (-not (Test-Path "$PSScriptRoot\data\*\queries.jsonl")) {
            & uv run --quiet "$PSScriptRoot\prepare_data.py"
            if ($LASTEXITCODE -ne 0) { throw 'Testdaten konnten nicht geladen werden' }
        }
        $ip = Get-PublicIp
        foreach ($try in 1..30) {
            & ssh -n @SshOpts -o BatchMode=yes "root@$ip" 'mkdir -p /opt/stack'
            if ($LASTEXITCODE -eq 0) { break }
            if ($try -eq 30) { throw 'SSH nicht erreichbar' }
            Start-Sleep -Seconds 5
        }
        & scp @SshOpts -q -r "$PSScriptRoot\server" "$PSScriptRoot\data" "root@${ip}:/opt/stack/"
        if ($LASTEXITCODE -ne 0) { throw 'Kopieren fehlgeschlagen' }
        # Zugaenge abgleichen: neue Dateien in ssh-keys\ kommen dazu, geloeschte verlieren den Zugang.
        $keysFile = "$PSScriptRoot\.authorized_keys"
        [IO.File]::WriteAllText($keysFile, ((Get-SshKeys) -join "`n") + "`n")
        & scp @SshOpts -q $keysFile "root@${ip}:/opt/stack/authorized_keys"
        if ($LASTEXITCODE -ne 0) { throw 'SSH-Schluessel konnten nicht uebertragen werden' }
        Remove-Item $keysFile
        Invoke-Remote $ip 'install -m 600 /opt/stack/authorized_keys /root/.ssh/authorized_keys'
        Save-Deadline
        Invoke-Remote $ip "chmod +x /opt/stack/server/*.sh /opt/stack/server/*.py && MAX_HOURS=$Hours /opt/stack/server/setup.sh"
    }
    'bench' {
        $ip = Get-PublicIp
        Start-Watcher
        Invoke-Remote $ip "STABLE=1 /opt/stack/server/bench.sh $Variant"
        New-Item -ItemType Directory -Force "$PSScriptRoot\results" | Out-Null
        $target = "$PSScriptRoot\results\report-$(Get-Date -Format yyyyMMdd-HHmm).md"
        & scp @SshOpts -q "root@${ip}:/opt/stack/server/out/report.md" $target
        if ($LASTEXITCODE -ne 0) { throw 'Bericht konnte nicht geholt werden' }
        "Bericht: $target"
        try { Save-Logs $ip } catch { "Logs nicht geholt: $_" }
    }
    'serve' {
        Invoke-Remote (Get-PublicIp) "STABLE=1 /opt/stack/server/serve.sh $Variant"
        Start-Watcher
    }
    'rerank' {
        $name = if ($Reranker) { $Reranker[0] } else { 'nemotron' }
        Invoke-Remote (Get-PublicIp) "/opt/stack/server/rerank.sh $name"
        Start-Watcher
    }
    'rerank-test' {
        # Misst alle Reranker nacheinander neben Darkstar. Nach einem Abbruch einfach nochmal starten, fertige Werte bleiben.
        if (-not (Test-Path "$PSScriptRoot\data\rerank\fragen.jsonl.gz")) { throw 'Testdaten fehlen: data\rerank, Format steht in server\rerank_test.py' }
        $names = if ($Reranker) { $Reranker } else { 'nemotron', 'qwen3', 'qwen3-recht', 'qwen3-4b' }
        $target = "$PSScriptRoot\results\rerank"
        $ip = Get-PublicIp
        Invoke-Remote $ip 'mkdir -p /opt/stack/data /opt/stack/results/rerank'
        & scp @SshOpts -q -r "$PSScriptRoot\data\rerank" "root@${ip}:/opt/stack/data/"
        if ($LASTEXITCODE -ne 0) { throw 'Testdaten konnten nicht uebertragen werden' }
        New-Item -ItemType Directory -Force $target | Out-Null
        Invoke-Remote $ip "STABLE=1 /opt/stack/server/serve.sh $Variant"
        Start-Watcher
        $test = '/opt/venv/bin/python -u /opt/stack/server/rerank_test.py'
        $failed = @()
        foreach ($name in $names) {
            # Scheitert einer, trotzdem mit dem naechsten weiter: Die Miete laeuft.
            try { Invoke-Remote $ip "/opt/stack/server/rerank.sh $name && $test last $name && $test werte $name --anteil $Share" }
            catch { "$name abgebrochen: $_"; $failed += $name }
            & scp @SshOpts -q -r "root@${ip}:/opt/stack/results/rerank/." $target
            if ($LASTEXITCODE -ne 0) { throw 'Ergebnisse konnten nicht geholt werden. Ursache: .\gpu.ps1 check' }
        }
        & uv run --quiet --no-project python "$PSScriptRoot\server\rerank_test.py" bericht
        if ($LASTEXITCODE -ne 0) { throw 'Bericht fehlgeschlagen, die Werte liegen in results\rerank' }
        "Bericht: $target\bericht.md"
        if ($failed) { throw "Nicht fertig: $($failed -join ', '). Nochmal starten macht dort weiter." }
    }
    'muse' {
        Invoke-Remote (Get-PublicIp) '/opt/stack/server/muse.sh'
        Start-Watcher
    }
    { $_ -in 'ocr', 'stt', 'llm', 'stack' } {
        Invoke-Remote (Get-PublicIp) "/opt/stack/server/$Command.sh"
        Start-Watcher
    }
    'gateway' {
        $ip = Get-PublicIp
        if (Test-Path $KeyFile) {  # vorhandenen Key weiterverwenden, auch auf einem neuen Server
            & scp @SshOpts -q $KeyFile "root@${ip}:/opt/stack/server/litellm.env"
            if ($LASTEXITCODE -ne 0) { throw 'Key konnte nicht uebertragen werden' }
        }
        Invoke-Remote $ip "PUBLIC_IP=$ip /opt/stack/server/gateway.sh"
        & scp @SshOpts -q "root@${ip}:/opt/stack/server/litellm.env" $KeyFile
        if ($LASTEXITCODE -ne 0) { throw 'Key konnte nicht geholt werden' }
        "API-Key steht in $KeyFile (LITELLM_MASTER_KEY), Modellnamen: qwen3-embedding-8b, reranker und muse-glimmer-1.5"
    }
    'embed' {
        if (-not $File -or -not (Test-Path $File)) { throw 'Datei fehlt: .\gpu.ps1 embed -File texte.jsonl' }
        $ip = Get-PublicIp
        Invoke-Remote $ip "STABLE=1 /opt/stack/server/serve.sh $Variant"
        Start-Watcher
        $tunnel = Start-Process ssh -PassThru -WindowStyle Hidden -ArgumentList ($SshOpts +
            @('-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes', '-N', '-L', '18000:127.0.0.1:8000', "root@$ip"))
        try {
            & uv run --quiet "$PSScriptRoot\embed.py" $File --variant $Variant --port 18000
            $code = $LASTEXITCODE
        } finally { Stop-Process -Id $tunnel.Id -ErrorAction SilentlyContinue }
        if ($code -eq 2) { ''; 'Suche die Ursache ...'; Show-Check | Tee-Object -Variable cause; Write-Event ($cause -match '^(URSACHE|ERGEBNIS)' -join ' ') }
        else { try { Save-Logs $ip } catch { "Logs nicht geholt: $_" } }
        if ($code -ne 0) { Write-Event "Ende mit Code $code"; exit $code }
    }
    'embed-test' {
        # Bettet den eigenen Testkorpus mit dem 4B ein und vergleicht es mit Darkstar 8B. Nach einem Abbruch einfach nochmal starten.
        $corpus = "$PSScriptRoot\workspace\korpus"
        $target = "$PSScriptRoot\workspace\ergebnisse"
        if (-not (Test-Path "$corpus\texte.jsonl.gz")) { throw 'Testkorpus fehlt: workspace\korpus, Format steht in server\embed_test.py' }
        $new = if ($PSBoundParameters.ContainsKey('Variant')) { $Variant } else { 'nvfp4-4b' }
        $ip = Get-PublicIp
        $remote = '/opt/stack/workspace'
        Invoke-Remote $ip "mkdir -p $remote/korpus $remote/ergebnisse"
        & scp @SshOpts -q "$corpus\texte.jsonl.gz" "$corpus\fragen.jsonl.gz" "root@${ip}:$remote/korpus/"
        if ($LASTEXITCODE -ne 0) { throw 'Testkorpus konnte nicht uebertragen werden' }
        New-Item -ItemType Directory -Force $target | Out-Null
        $serve = 'STABLE=1 /opt/stack/server/serve.sh'
        $test = '/opt/venv/bin/python -u /opt/stack/server/embed_test.py'
        Start-Watcher
        # Darkstar zuletzt: Vom 8B fehlt nur das Tempo, und rerank-test braucht es danach ohnehin.
        foreach ($step in "$serve $new && $test einbetten $new && $test tempo $new && $test suche $new",
            "$serve nvfp4-ds && $test tempo nvfp4-ds") {
            Invoke-Remote $ip $step
            & scp @SshOpts -q "root@${ip}:$remote/ergebnisse/t*-*" $target
            if ($LASTEXITCODE -ne 0) { throw 'Ergebnisse konnten nicht geholt werden. Ursache: .\gpu.ps1 check' }
            if (-not $copy) {
                # Die Vektoren (1024 Dimensionen, 1,4 GB) nebenher holen: Mit ihnen laesst sich spaeter ohne GPU ein Index bauen.
                $copy = Start-Process scp -PassThru -NoNewWindow -ArgumentList ($SshOpts +
                    @('-q', "root@${ip}:$remote/ergebnisse/kurz-$new-1024.f16", "`"$target`""))
                $null = $copy.Handle  # sonst fehlt spaeter der ExitCode
            }
        }
        'Hole noch die Vektoren ...'
        $copy.WaitForExit()
        if ($copy.ExitCode -ne 0) { throw 'Vektoren konnten nicht geholt werden, die Treffer sind aber da. Vor "down" nochmal starten.' }
        & uv run --quiet "$PSScriptRoot\server\embed_test.py" bericht
        if ($LASTEXITCODE -ne 0) { throw 'Bericht fehlgeschlagen, die Treffer liegen in workspace\ergebnisse' }
        "Bericht: $target\bericht.md"
    }
    'check' { Show-Check }
    'logs' { Save-Logs (Get-PublicIp) }
    'watch' {
        # Schaut jede Minute, ob ein Lauf seit 5 Minuten vorbei ist, und endet, sobald der Server aus oder geloescht ist.
        $single = New-Object Threading.Mutex($false, 'gpu-temp-watch')
        try { if (-not $single.WaitOne(0)) { 'Laeuft schon.'; exit } } catch [Threading.AbandonedMutexException] { }
        $last = ''
        while ($true) {
            try {
                $server = Get-GpuServer
                if (-not $server -or $server.state -eq 'stopped') { break }
                if ($server.state -eq 'started') { Send-Reports }
                $last = ''
            } catch {
                if ("$_" -ne $last) { Write-Event "FEHLER, neuer Versuch jede Minute: $_"; "$_" }  # denselben Fehler nur einmal melden
                $last = "$_"
            }
            Start-Sleep -Seconds 60
        }
    }
    'resume' {
        while ($true) {
            $server = Get-GpuServer
            if (-not $server) { throw "Server $Name existiert nicht. Erst: .\gpu.ps1 up" }
            if ($server.state -eq 'started') { break }
            if ($server.state -eq 'stopped') {
                & $Upctl server start $Name
                if ($LASTEXITCODE -ne 0) {
                    'Start hat nicht geklappt, vermutlich gerade keine Karte frei. Neuer Versuch in 2 Minuten (Strg+C bricht ab)'
                    Start-Sleep -Seconds 120
                    continue
                }
            }
            Start-Sleep -Seconds 10  # "start" kehrt sofort zurueck, hier auf den Zustand "started" warten
        }
        $ip = Get-PublicIp
        foreach ($try in 1..30) {
            & ssh -n @SshOpts -o BatchMode=yes "root@$ip" "shutdown -c; shutdown -h +$($Hours * 60)"
            if ($LASTEXITCODE -eq 0) { break }
            if ($try -eq 30) { throw 'SSH nicht erreichbar' }
            Start-Sleep -Seconds 5
        }
        Save-Deadline
        Start-Watcher
        "Laeuft wieder, Notbremse in $Hours Stunden. Jetzt den abgebrochenen Befehl nochmal starten."
    }
    'tunnel' {
        $ip = Get-PublicIp
        'API unter http://localhost:8000/v1/embeddings (Strg+C beendet)'
        & ssh @SshOpts -N -L 8000:127.0.0.1:8000 "root@$ip"
    }
    'ssh' { & ssh @SshOpts "root@$(Get-PublicIp)" }
    'extend' { Invoke-Remote (Get-PublicIp) "shutdown -c; shutdown -h +$($Hours * 60)"; Save-Deadline }
    'status' {
        Invoke-Upctl server list
        Invoke-Upctl storage list
        Invoke-Upctl account show
    }
    'down' {
        $server = Get-GpuServer
        if ($server -and -not $Force) {
            try {
                if ($server.state -ne 'started') { throw "Server ist '$($server.state)'." }
                Save-Logs (Get-ServerIp $server)
                try { Send-Reports -Final } catch { "Kein PR fuer den letzten Lauf, die Logs liegen aber lokal: $_" }
            } catch {
                throw "NICHTS GELOESCHT, es kostet weiter. Die Logs liessen sich nicht holen: $_ Trotzdem loeschen: .\gpu.ps1 down -Force"
            }
        }
        if ($server) { Invoke-Upctl server delete $Name --stop --delete-storages }
        'Uebrig (sollte beides leer sein):'
        Invoke-Upctl server list
        Invoke-Upctl storage list
    }
}
Write-Event 'fertig'
