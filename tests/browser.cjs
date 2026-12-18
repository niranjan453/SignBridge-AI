const {chromium}=require('playwright'),fs=require('fs'),crypto=require('crypto')
const home=process.env.TEST_UI || 'http://127.0.0.1:3100',api=process.env.TEST_API || 'http://127.0.0.1:8100/api/v1',base=process.env.SPRING_FIXTURES+'/',checks={}
function check(name,ok){if(!ok)process.exitCode=1;checks[name]=ok?'passed':'failed';console.log(name,checks[name]);fs.writeFileSync('tests/browser.json',JSON.stringify(checks,null,2))}
;(async()=>{
const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-background-networking','--disable-sync','--no-first-run']})
const ctx=await browser.newContext({permissions:['clipboard-read','clipboard-write'],viewport:{width:1400,height:960}})
const page=await ctx.newPage();page.setDefaultTimeout(60000)
page.on('pageerror',e=>console.log('pageerror',e.message))
const btn=name=>page.getByRole('button',{name,exact:true})
const go=async path=>{await page.goto(home+path,{waitUntil:'domcontentloaded',timeout:120000});await page.waitForTimeout(900)}
const email='qa'+Date.now()+'@example.com', password=crypto.randomBytes(15).toString('hex')
let key
try{
await go('/register')
await page.locator('form input').nth(0).fill('Integration QA')
await page.locator('input[type=email]').fill(email)
await page.locator('input[type=password]').fill(password)
await page.locator('form button[type=submit]').click()
await page.waitForURL('**/dashboard')
key=await page.evaluate(()=>localStorage.getItem('signbridge-token'))
check('Registration and sign-in',!!key)
await go('/sign-to-text')
check('Frontend startup',await btn('Recorded video').isVisible()&&await btn('Live camera').isVisible())
const picker=page.locator('input[type=file]')
async function upload(file){
 await picker.setInputFiles(file)
 await page.waitForTimeout(250)
 const promise=page.waitForResponse(r=>r.url().endsWith('/translations/sign-to-text')&&r.request().method()==='POST')
 await btn('Recognize').click();const res=await promise;await page.waitForTimeout(350);return res
}
let response=await upload(base+'demo_samples/Bird_0.mp4')
check('Video preview',await page.locator('video').evaluate(v=>v.readyState>=1))
check('Recorded upload with ML',response.ok()&&await page.locator('.result-word').innerText()==='Bird')
check('Confidence and latency',/% confidence.*ms/.test(await page.getByTestId('confidence').innerText()))
await btn('Copy text').click();await page.waitForTimeout(300)
check('Clipboard',await page.evaluate(()=>navigator.clipboard.readText())==='Bird.')
await btn('Clear text').click()
check('Clear result',await page.getByTestId('history').innerText()==='—')
for(const [id,label] of [['0029','Hi / Hello'],['0033','How are you?']]){
 const res=await upload(base+'greetings/clips/MVI_'+id+'.MOV')
 check('Upload '+label,res.ok()&&await page.locator('.result-word').innerText()===label)
}
check('History accumulation',await page.getByTestId('history').innerText()==='Hi / Hello. How are you?')
await upload(base+'temp/unsupported.mp4')
check('Unknown feedback',await page.locator('.status').innerText()==='Unknown sign')
response=await upload({name:'broken.mp4',mimeType:'video/mp4',buffer:Buffer.from('invalid video')})
check('Invalid upload',response.status()===422&&await page.getByText('Invalid or incomplete video',{exact:true}).isVisible())
await go('/history')
await page.getByText('Bird',{exact:true}).first().waitFor({timeout:15000})
check('Database-backed history',await page.getByText('How are you?',{exact:true}).first().isVisible())
for(const [id,label] of [['0029','Hi / Hello'],['0033','How are you?']]){
 await go('/sign-to-text');await picker.setInputFiles(base+'greetings/clips/MVI_'+id+'.MOV')
 await page.evaluate(async()=>{
  const video=document.createElement('video');video.muted=true;video.loop=true;video.playsInline=true
  video.src=URL.createObjectURL(document.querySelector('input[type=file]').files[0]);await video.play()
  navigator.mediaDevices.getUserMedia=async()=>{video.currentTime=0;return video.captureStream()}
 })
 await btn('Live camera').click()
 const ws=page.waitForEvent('websocket',{predicate:w=>w.url().includes('sign-recognition')})
 await btn('Start Camera').click();await ws
 await page.waitForFunction(w=>document.querySelector('[data-testid=history]').textContent.includes(w),label,{timeout:75000})
 check('WebSocket browser replay '+label,true)
 await page.waitForTimeout(2000);await btn('Stop Camera').click()
 check('Duplicate suppression '+label,(await page.getByTestId('history').innerText()).split(label).length===2)
}
await go('/settings')
const save=page.getByLabel('Save accepted translations to history')
await save.uncheck();await btn('Save Settings').click();await page.waitForTimeout(400)
const me=async(path,k)=>fetch(api+path,{headers:{Authorization:'Bearer '+k}})
check('Settings persistence',!(await (await me('/users/me/settings',key)).json()).save_history)
await page.getByText('Sign out',{exact:false}).first().click();await page.waitForURL('**/login')
check('Logout revokes token',(await me('/users/me',key)).status===401)
await page.locator('input[type=email]').fill(email);await page.locator('input[type=password]').fill(password)
await page.locator('form button[type=submit]').click();await page.waitForURL('**/dashboard')
key=await page.evaluate(()=>localStorage.getItem('signbridge-token'));check('Login',!!key)
}finally{
 if(key)await fetch(api+'/users/me',{method:'DELETE',headers:{Authorization:'Bearer '+key}})
 await browser.close()
}
})().catch(e=>{console.error(e);process.exitCode=1})
