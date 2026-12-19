import asyncio, json, base64, sys, aiohttp
async def main(urls, outs):
    async with aiohttp.ClientSession() as s:
        tabs=await (await s.get("http://127.0.0.1:9333/json")).json()
        ws_url=[t for t in tabs if t["type"]=="page"][0]["webSocketDebuggerUrl"]
        async with s.ws_connect(ws_url, max_msg_size=0) as ws:
            i=0; pend={}
            async def call(m,p=None):
                nonlocal i; i+=1; me=i; await ws.send_json({"id":me,"method":m,"params":p or {}})
                while True:
                    msg=await ws.receive_json()
                    if msg.get("method")=="Network.responseReceived" and msg["params"]["response"]["status"]>=400: print("404", msg["params"]["response"]["url"])
                    if msg.get("id")==me: return msg.get("result",{})
            await call("Network.enable")
            for url,out in zip(urls,outs):
                await call("Page.navigate",{"url":url})
                for _ in range(60):
                    await asyncio.sleep(0.5)
                    r=await call("Runtime.evaluate",{"expression":"!!(window.sim&&sim.yard())","returnByValue":True})
                    if r.get("result",{}).get("value"): break
                await asyncio.sleep(4)  # models + textures finish
                r=await call("Runtime.evaluate",{"expression":"JSON.stringify((()=>{const t=sim.shot();return{ms:t.ms}})())","returnByValue":True})
                print(out, r.get("result",{}).get("value"))
                r=await call("Page.captureScreenshot",{"format":"png"})
                open(out,"wb").write(base64.b64decode(r["data"]))
asyncio.run(main(sys.argv[1::2], sys.argv[2::2]))
