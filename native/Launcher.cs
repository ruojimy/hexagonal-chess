using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Diagnostics;
using System.Threading;
using System.Windows.Forms;

class Launcher {
    [STAThread] static void Main(){
        try{
            string baseDir=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"HexChessOnline","client");
            string dest=Path.Combine(baseDir,BuildId.Value);
            using(var mutex=new Mutex(false,@"Local\HexChessOnlineExtract")){
                try{mutex.WaitOne();}catch(AbandonedMutexException){}
                try{
                    if(!Directory.Exists(dest)){
                        Directory.CreateDirectory(baseDir);
                        string temp=Path.Combine(baseDir,"stage-"+Guid.NewGuid().ToString("N"));
                        Directory.CreateDirectory(temp);
                        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
                        using(var zip=new ZipArchive(stream,ZipArchiveMode.Read)){
                            foreach(var item in zip.Entries){
                                if(item.FullName.EndsWith("/"))continue;
                                string path=Path.GetFullPath(Path.Combine(temp,item.FullName));
                                if(!path.StartsWith(temp+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException();
                                Directory.CreateDirectory(Path.GetDirectoryName(path));item.ExtractToFile(path);
                            }
                        }
                        Directory.Move(temp,dest);
                    }
                }finally{mutex.ReleaseMutex();}
            }
            Process.Start(new ProcessStartInfo(Path.Combine(dest,"HexChess.exe")){WorkingDirectory=dest,UseShellExecute=false});
        }catch(Exception ex){MessageBox.Show(ex.Message,"六边形国际象棋");}
    }
}
