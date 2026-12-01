package cn.hexchess.online;

import android.app.Activity;
import android.os.Bundle;
import android.net.Uri;
import android.webkit.*;
import android.widget.Toast;
import org.json.JSONObject;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.*;
import android.content.res.AssetManager;

public class MainActivity extends Activity {
    private WebView web;
    private final ExecutorService io=Executors.newFixedThreadPool(6);
    private static final String ORIGIN="https://hexchess.local";
    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        web=new WebView(this); setContentView(web);
        WebSettings settings=web.getSettings();settings.setJavaScriptEnabled(true);settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);settings.setAllowContentAccess(false);settings.setSupportMultipleWindows(false);
        web.setWebChromeClient(new WebChromeClient());
        web.setWebViewClient(new WebViewClient(){
            @Override public boolean shouldOverrideUrlLoading(WebView view,WebResourceRequest r) {
                return !ORIGIN.equals(r.getUrl().getScheme()+"://"+r.getUrl().getAuthority());
            }
            @Override public WebResourceResponse shouldInterceptRequest(WebView view,WebResourceRequest req){
                Uri u=req.getUrl();String path=u.getPath();
                if(!"hexchess.local".equals(u.getHost())||!"https".equals(u.getScheme())||path==null||path.contains(".."))
                    return new WebResourceResponse("text/plain","UTF-8",null);
                String file=path.equals("/")?"index.html":path.substring(1);
                String type=file.endsWith(".js")?"text/javascript":file.endsWith(".css")?"text/css":file.endsWith(".json")?"application/json":file.endsWith(".html")?"text/html":"application/octet-stream";
                try{return new WebResourceResponse(type,type.startsWith("text/")?"UTF-8":null,getAssets().open("web/"+file,AssetManager.ACCESS_STREAMING));}
                catch(IOException ex){return new WebResourceResponse("text/plain","UTF-8",404,"Not Found",null,null);}
            }
        });
        web.addJavascriptInterface(new Bridge(),"HexDevice");
        web.loadUrl(ORIGIN+"/index.html");
    }
    public class Bridge {
        @JavascriptInterface public void send(String text) {
            if(text==null||text.length()>12000)return;
            io.execute(()->{
                JSONObject reply=new JSONObject();HttpURLConnection c=null;
                try{
                    JSONObject d=new JSONObject(text); reply.put("id",d.getInt("id"));
                    if(!"request".equals(d.getString("command")))throw new IOException("未知请求");
                    URI base=new URI(d.getString("endpoint"));
                    String scheme=base.getScheme(),host=base.getHost();
                    if(host==null||(!"http".equals(scheme)&&!"https".equals(scheme))||base.getUserInfo()!=null||!host.matches("[0-9.]+|\\[[0-9a-fA-F:.]+\\]"))throw new IOException("请填写房主 IPv4 或 IPv6 地址");
                    String path=d.getString("path");if(!path.matches("^/api/(rooms(?:/[0-9a-f]{10}(?:/(?:join|moves|play|leave|seat|rematch|resign|draw))?)?|champion|candidates)(?:\\?[^#\\s]*)?$"))throw new IOException("未知请求");
                    String method=d.getString("method");if(!method.equals("GET")&&!method.equals("POST"))throw new IOException("无效方法");
                    c=(HttpURLConnection)base.resolve(path).toURL().openConnection();c.setInstanceFollowRedirects(false);c.setConnectTimeout(6000);c.setReadTimeout(30000);c.setRequestMethod(method);
                    String auth=d.optString("key");if(!auth.isEmpty())c.setRequestProperty("Authorization",auth);
                    if(method.equals("POST")){c.setDoOutput(true);c.setRequestProperty("Content-Type","application/json");try(OutputStream o=c.getOutputStream()){o.write(d.optString("body").getBytes(StandardCharsets.UTF_8));}}
                    int code=c.getResponseCode();reply.put("status",code);
                    InputStream source=code>=400?c.getErrorStream():c.getInputStream();
                    ByteArrayOutputStream bytes=new ByteArrayOutputStream();
                    if(source!=null)try(InputStream in=source){byte[] buf=new byte[4096];int n;while((n=in.read(buf))!=-1){if(bytes.size()+n>524288)throw new IOException("响应过大");bytes.write(buf,0,n);}}
                    reply.put("body",bytes.toString("UTF-8"));
                }catch(Exception ex){try{reply.put("error",ex.getMessage()==null?"网络连接失败":ex.getMessage());}catch(Exception ignored){}}
                finally {if(c!=null)c.disconnect();}
                runOnUiThread(()->{if(!isFinishing()&&!isDestroyed()&&web.getUrl()!=null&&web.getUrl().startsWith(ORIGIN+"/"))web.evaluateJavascript("window.hexNativeReply("+reply.optInt("id")+","+reply.toString()+")",null);});
            });
        }
    }
    @Override public void onBackPressed(){if(web.canGoBack())web.goBack();else super.onBackPressed();}
    @Override public void onDestroy(){io.shutdownNow();web.removeJavascriptInterface("HexDevice");web.destroy();super.onDestroy();}
}
