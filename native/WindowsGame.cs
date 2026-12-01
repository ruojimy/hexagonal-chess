using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

class Game : Form {
    [System.Runtime.InteropServices.DllImport("user32.dll")]
    static extern uint GetDpiForWindow(IntPtr window);
    readonly WebView2 web = new WebView2();
    readonly JavaScriptSerializer json = new JavaScriptSerializer();
    readonly HttpClient client = new HttpClient(new HttpClientHandler { AllowAutoRedirect=false }) { Timeout=TimeSpan.FromSeconds(33) };
    readonly string home=AppDomain.CurrentDomain.BaseDirectory;
    readonly string cache=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"HexChessOnline");
    Process host;
    Game() {
        ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
        ServicePointManager.DefaultConnectionLimit=12;
        Text="六边形国际象棋";
        Icon=System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        AutoScaleDimensions=new System.Drawing.SizeF(96,96);
        AutoScaleMode=AutoScaleMode.Dpi;
        StartPosition=FormStartPosition.CenterScreen;
        web.Dock=DockStyle.Fill; Controls.Add(web);
        Shown+=async (s,e)=>{try{
            FitInitialWindow();
            var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(cache,"WebView"),null);
            await web.EnsureCoreWebView2Async(env);
            web.CoreWebView2.SetVirtualHostNameToFolderMapping("hexchess.local",Path.Combine(home,"web"),CoreWebView2HostResourceAccessKind.DenyCors);
            web.CoreWebView2.NavigationStarting+=(o,a)=>{Uri dest;if(!Uri.TryCreate(a.Uri,UriKind.Absolute,out dest)||dest.Scheme!="https"||dest.Host!="hexchess.local")a.Cancel=true;};
            web.CoreWebView2.NewWindowRequested+=(o,a)=>a.Handled=true;
            web.CoreWebView2.WebMessageReceived+=Message;
            web.Source=new Uri("https://hexchess.local/index.html");
        }catch(Exception ex){MessageBox.Show("游戏启动失败。请检查 Microsoft Edge WebView2 Runtime。\n"+ex.Message);Close();}};
        FormClosed+=(s,e)=>{if(host!=null&&!host.HasExited)host.Kill();client.Dispose();};
    }
    void FitInitialWindow() {
        var work=Screen.FromHandle(Handle).WorkingArea;
        double scale;
        try { scale=GetDpiForWindow(Handle)/96.0; }
        catch(EntryPointNotFoundException) { using(var g=CreateGraphics())scale=g.DpiX/96.0; }
        Size=new System.Drawing.Size(Math.Min(work.Width,(int)Math.Round(1040*scale)),
                                     Math.Min(work.Height,(int)Math.Round(850*scale)));
        CenterToScreen();
    }
    static string Str(Dictionary<string,object> d,string k){object v;return d.TryGetValue(k,out v)?Convert.ToString(v):"";}
    static Uri Target(string endpoint,string path) {
        Uri u;IPAddress ip;
        if(!Uri.TryCreate(endpoint,UriKind.Absolute,out u)||u.UserInfo!=""||u.AbsolutePath!="/"||u.Query!=""||u.Fragment!=""||
          !(u.Scheme=="http"||u.Scheme=="https")||!IPAddress.TryParse(u.Host.Trim('[',']'),out ip))throw new Exception("直连地址需要填写 IPv4 或 IPv6 地址");
        if(!System.Text.RegularExpressions.Regex.IsMatch(path,@"^/api/(rooms(?:/[0-9a-f]{10}(?:/(?:join|moves|play|leave|seat|rematch|resign|draw))?)?|champion|candidates)(?:\?[^#\s]*)?$"))throw new Exception("未知请求");
        return new Uri(u,path);
    }
    async Task<string> StartHost() {
        if(host==null||host.HasExited){
            var psi=new ProcessStartInfo(Path.Combine(home,"node.exe"),"online/server.mjs"){WorkingDirectory=Path.Combine(home,"host"),UseShellExecute=false,CreateNoWindow=true};
            psi.EnvironmentVariables["HEX_HOST"]="::";psi.EnvironmentVariables["HEX_PORT"]="5186";psi.EnvironmentVariables["HEX_DATA"]=Path.Combine(cache,"host-data");
            host=Process.Start(psi);
            for(int i=0;i<40;i++){await Task.Delay(100);if(host.HasExited)throw new Exception("房主端口 5186 已占用，或服务启动失败");try{using(var check=await client.GetAsync("http://127.0.0.1:5186/health"))if(check.IsSuccessStatusCode)break;}catch(HttpRequestException){}}
            using(var health=await client.GetAsync("http://127.0.0.1:5186/health"))health.EnsureSuccessStatusCode();
        }
        return string.Join("  ",NetworkInterface.GetAllNetworkInterfaces().Where(n=>n.OperationalStatus==OperationalStatus.Up && n.NetworkInterfaceType!=NetworkInterfaceType.Loopback).SelectMany(n=>n.GetIPProperties().UnicastAddresses).Select(a=>a.Address).Where(a=>!a.IsIPv6LinkLocal).Select(a=>a.AddressFamily==AddressFamily.InterNetworkV6?"["+a+"]:5186":a+":5186"));
    }
    async void Message(object sender,CoreWebView2WebMessageReceivedEventArgs e){
        if(!e.Source.StartsWith("https://hexchess.local/",StringComparison.Ordinal))return;
        int id=0;object reply;
        try{
            var d=json.Deserialize<Dictionary<string,object>>(e.WebMessageAsJson);id=Convert.ToInt32(d["id"]);
            if(Str(d,"command")=="host")reply=new {id,body=await StartHost()};
            else {
                string method=Str(d,"method");if(method!="GET"&&method!="POST")throw new Exception("无效请求");
                using(var req=new HttpRequestMessage(new HttpMethod(method),Target(Str(d,"endpoint"),Str(d,"path")))){
                    if(Str(d,"key")!="")req.Headers.Add("Authorization",Str(d,"key"));
                    if(method=="POST")req.Content=new StringContent(Str(d,"body"),System.Text.Encoding.UTF8,"application/json");
                    using(var res=await client.SendAsync(req))reply=new {id,status=(int)res.StatusCode,body=await res.Content.ReadAsStringAsync()};
                }
            }
        }catch(Exception ex){reply=new {id,error=ex.GetBaseException().Message};}
        if(!IsDisposed && web.CoreWebView2!=null)web.CoreWebView2.PostWebMessageAsJson(json.Serialize(reply));
    }
    [STAThread] static void Main(){Application.EnableVisualStyles();Application.Run(new Game());}
}
