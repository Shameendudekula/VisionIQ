import type {Page} from "@playwright/test";

// Encode twelve independent frames using the test browser. Build a seekable
// ISO BMFF sample table directly so this test has no file or codec download.
export async function makeClip(page: Page) {
  const frames = await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = 160;
    canvas.height = 96;
    const ctx = canvas.getContext("2d")!;
    const packets:number[][]=[];
    const encoder=new VideoEncoder({
      output(chunk){
        const bytes=new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        packets.push(Array.from(bytes));
      },
      error(e){throw e;}
    });
    encoder.configure({codec:"vp09.00.10.08",width:160,height:96,framerate:6,bitrate:250000});
    for(let i=0;i<12;i++){
      ctx.fillStyle=i<6?"blue":"red";
      ctx.fillRect(0,0,160,96);
      const frame=new VideoFrame(canvas,{timestamp:Math.round(i*1e6/6)});
      encoder.encode(frame,{keyFrame:true});
      frame.close();
    }
    await encoder.flush();
    encoder.close();
    return packets;
  });
  const str=(s:string)=>Buffer.from(s,"ascii");
  const u=(...n:number[])=>{
    const b=Buffer.alloc(n.length*4);
    n.forEach((v,i)=>b.writeUInt32BE(v,4*i));
    return b;
  };
  const box=(name:string,...data:Buffer[])=>{
    const payload=Buffer.concat(data);
    return Buffer.concat([u(payload.length+8),str(name),payload]);
  };
  const ftyp=box("ftyp",str("isom"),u(512),str("isomiso6mp41"));
  const mdat=box("mdat",...frames.map(f=>Buffer.from(f)));
  const matrix=u(65536,0,0,0,65536,0,0,0,1<<30);
  const mvhd=box("mvhd",u(0,0,0,600,1200,65536,1<<24,0,0),matrix,Buffer.alloc(24),u(2));
  const tkhd=box("tkhd",u(7,0,0,1,0,1200,0,0,0,0),matrix,u(160<<16,96<<16));
  const mdhd=box("mdhd",u(0,0,0,600,1200,0x55c40000));
  const hdlr=box("hdlr",u(0,0),str("vide"),Buffer.alloc(13));
  const vmhd=box("vmhd",u(1,0,0));
  const dinf=box("dinf",box("dref",u(0,1),box("url ",u(1))));
  const entry=Buffer.alloc(78);
  entry.writeUInt16BE(1,6);
  entry.writeUInt16BE(160,24);
  entry.writeUInt16BE(96,26);
  entry.writeUInt32BE(72<<16,28);
  entry.writeUInt32BE(72<<16,32);
  entry.writeUInt16BE(1,40);
  entry.writeUInt16BE(24,74);
  entry.writeUInt16BE(65535,76);
  const vp=box("vp09",entry,box("vpcC",u(1<<24),Buffer.from([0,10,0x82,1,1,1,0,0])));
  const table=box("stbl",box("stsd",u(0,1),vp),box("stts",u(0,1,frames.length,100)),
    box("stsc",u(0,1,1,frames.length,1)),box("stsz",u(0,0,frames.length,...frames.map(f=>f.length))),
    box("stco",u(0,1,ftyp.length+8)));
  const trak=box("trak",tkhd,box("mdia",mdhd,hdlr,box("minf",vmhd,dinf,table)));
  return Buffer.concat([ftyp,mdat,box("moov",mvhd,trak,box("udta",str("private-clip-marker")))]);
}
