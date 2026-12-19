; Inno Setup script for Masri Flow. Build it with packaging/build.ps1, which passes the version:
;   ISCC.exe /DAppVersion=0.4.0 /DAppNumericVersion=0.4.0.0 packaging\installer.iss
; Per-user install (no admin rights): %LOCALAPPDATA%\Programs\Masri Flow

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef AppNumericVersion
  #define AppNumericVersion "0.0.0.0"
#endif

#define AppName "Masri Flow"
#define AppExe "MasriFlow.exe"
#define AppUrl "https://github.com/HossamMarey/masri-flow"

[Setup]
; Never change AppId: Windows uses it to find the installed copy when updating.
AppId={{7B3FFD45-EA42-4BDD-8DDD-EF3C5F94C2E3}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Masri Flow contributors
AppPublisherURL={#AppUrl}
AppSupportURL={#AppUrl}/issues
AppUpdatesURL={#AppUrl}/releases
VersionInfoVersion={#AppNumericVersion}
VersionInfoProductVersion={#AppVersion}
VersionInfoDescription={#AppName} Setup
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; The app holds this mutex while it runs, so Setup and Uninstall ask the user to quit it first.
AppMutex=Local\MasriFlow-single-instance
LicenseFile=..\LICENSE
SetupIconFile=..\build\masri-flow.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
OutputDir=..\dist
OutputBaseFilename=MasriFlow-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
english.RemoveUserData=Also delete your Masri Flow settings, logs and downloaded speech models?%n%nYour API keys stay in Windows Credential Manager.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Remove the previous version's bundled libraries so an update never mixes old and new files.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\MasriFlow\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
  begin
    { The app adds itself to "start at sign-in"; don't leave a dead entry behind. }
    RegDeleteValue(HKEY_CURRENT_USER, 'Software\Microsoft\Windows\CurrentVersion\Run', 'MasriFlow');
    if not UninstallSilent then
      if MsgBox(CustomMessage('RemoveUserData'), mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      begin
        DelTree(ExpandConstant('{userappdata}\MasriFlow'), True, True, True);
        DelTree(ExpandConstant('{localappdata}\MasriFlow'), True, True, True);
      end;
  end;
end;
