; Inno Setup Script for Kyn
#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

[Setup]
AppId={{8F9D4E6B-2A1C-4E5F-9B8D-7C6A5E4D3C2B}
AppName=Kyn
AppVersion={#MyAppVersion}
AppPublisher=Khang (Kyn)
AppPublisherURL=https://github.com/tranhuykhang31032013-koocbiet/Kyn
DefaultDirName={localappdata}\Programs\Kyn
DefaultGroupName=Kyn
PrivilegesRequired=lowest
ChangesEnvironment=yes
ChangesAssociations=yes
OutputDir=..\..\..\dist\installer
OutputBaseFilename=Kyn-Setup-windows-x64
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupIconFile=..\..\..\assets\kyn-icon.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "addtopath"; Description: "Add Kyn to user PATH (recommended)"; Flags: checkedonce
Name: "associatepvn"; Description: "Associate .kyn and .kyn files with Kyn"; Flags: checkedonce

[Files]
Source: "..\..\..\dist\kyn.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\..\dist\kyn-engine.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}'))
Root: HKCU; Subkey: "Software\Classes\.kyn"; ValueType: string; ValueName: ""; ValueData: "Kyn.Script"; Flags: uninsdeletevalue; Tasks: associatepvn
Root: HKCU; Subkey: "Software\Classes\.kyn"; ValueType: string; ValueName: ""; ValueData: "Kyn.Script"; Flags: uninsdeletevalue; Tasks: associatepvn
Root: HKCU; Subkey: "Software\Classes\Kyn.Script"; ValueType: string; ValueName: ""; ValueData: "Kyn Script"; Flags: uninsdeletekey; Tasks: associatepvn
Root: HKCU; Subkey: "Software\Classes\Kyn.Script\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\kyn.exe"" ""%1"" %*"; Tasks: associatepvn

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
