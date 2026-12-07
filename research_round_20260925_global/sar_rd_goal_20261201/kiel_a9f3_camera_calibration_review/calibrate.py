from pathlib import Path
import json,math
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from shapely.geometry import Polygon
from xml.etree import ElementTree as ET

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
MODEL='DESHPDHK0005bb1n'
ROOF=((574103.648,6019704.459,45.206),(574074.623,6019738.660,45.206),(574059.278,6019725.669,45.206))
FRAME=((672,360),(728,355),(757,353))


def utm(lon,lat):
    axis=6378137.
    ecc=.006694380023
    scale=.9996
    angle=math.radians(lat)
    sec=ecc/(1-ecc)*math.cos(angle)**2
    normal=axis/(1-ecc*math.sin(angle)**2)**.5
    tangent=math.tan(angle)**2
    spread=math.radians(lon-9)*math.cos(angle)
    arc=axis*((1-ecc/4-3*ecc**2/64-5*ecc**3/256)*angle
        -(3*ecc/8+3*ecc**2/32+45*ecc**3/1024)*math.sin(2*angle)
        +(15*ecc**2/256+45*ecc**3/1024)*math.sin(4*angle)
        -(35*ecc**3/3072)*math.sin(6*angle))
    easting=500000+scale*normal*(spread+(1-tangent+sec)*spread**3/6
        +(5-18*tangent+tangent**2+72*sec-58*ecc/(1-ecc))*spread**5/120)
    northing=scale*(arc+normal*math.tan(angle)*(spread**2/2
        +(5-tangent+9*sec+4*sec**2)*spread**4/24
        +(61-58*tangent+tangent**2+600*sec-330*ecc/(1-ecc))*spread**6/720))
    return easting,northing


def normalized_constraint_rank(points,pixels):
    points=np.c_[points-np.mean(points,axis=0),np.ones(len(points))]
    zeros=np.zeros(4)
    rows=[]
    for p,(u,v) in zip(points,np.asarray(pixels)-np.mean(pixels,axis=0)):
        rows.extend([np.r_[p,zeros,-u*p],np.r_[zeros,p,-v*p]])
    return int(np.linalg.matrix_rank(rows))


def test_camera(roof,uv,water,visible_water):
    origin=np.asarray((*utm(10.14003,54.32285),0))
    roof=np.asarray(roof)-origin
    water=np.asarray(water)-origin
    frame=np.asarray(uv)
    principal=np.array([499.5,281.])
    result=[]
    for elevation in (30,40,50,60):
        def project(pts,params):
            easting,northing,focal=params[:3]
            relative=pts-np.array([easting,northing,elevation])
            # At the initial south-looking pose, right is west and down is decreasing height.
            oriented=relative[:,[0,2,1]]*np.array([-1,-1,-1])
            oriented=Rotation.from_rotvec(params[3:]).apply(oriented)
            return principal+focal*oriented[:,:2]/oriented[:,2,None]
        lower=[-25,-25,350,-.7,-.8,-.4]
        upper=[25,25,1400,.7,.8,.4]
        x=least_squares(lambda p:(project(roof,p)-frame).ravel(),[0,0,850,0,-.4,0],bounds=(lower,upper))
        projected_water=Polygon(project(water,x.x))
        overlap=projected_water.intersection(visible_water).area
        result.append({'assumed_height_m':elevation,'roof_rms_display_px':float(np.mean(np.sum((project(roof,x.x)-frame)**2,axis=1))**.5),
                       'water_polygon_image_centroid_xy':list(projected_water.centroid.coords[0]),
                       'map_polygon_area_display_px2':projected_water.area,
                       'common_with_visual_water_display_px2':overlap,'fit_is_diagnostic_only':True})
    return result


def assess(xml,prior):
    root=ET.fromstring(xml)
    key='{http://www.opengis.net/gml}id'
    objects=root.findall('./{*}cityObjectMember/{*}Building')
    target=next(x for x in objects if x.attrib.get(key)==MODEL)
    all_vertices=np.vstack([np.fromstring(y.text,sep=' ').reshape(-1,3) for y in target.findall('.//{*}posList') if y.text])
    top=np.max(all_vertices[:,2])
    assert all(np.any(np.all(np.isclose(all_vertices,p,rtol=0,atol=.001),axis=1)) for p in ROOF)
    assert np.ptp(np.asarray(ROOF)[:,2])==0
    water=[(*utm(*p),0.) for p in prior['visual_interest_geometry_DOP20_only']['vertices_lon_lat']]
    prior_pixels=prior['separately_outlined_10713_visual_candidate_only']['vertices_display_xy']
    assert normalized_constraint_rank(np.asarray(ROOF),FRAME)==6
    return {'building_id':MODEL,'gml_buildings_in_tile':len(objects),'roof_top_source_height':float(top),
            'model_floor_height':float(np.min(all_vertices[:,2])),'manual_roof_match_screen_points':FRAME,
            'model_roof_vertex_proposals':ROOF,'model_roof_manual_correspondence_status':'indicative only, silhouette corners uncertain',
            'independent_waterline_controls':0,'independent_holdout_controls':0,
            'unconstrained_projective_dof_after_three_matches':5,
            'prior_water_roi_map_only_km2':prior['visual_interest_geometry_DOP20_only']['approx_km2'],
            'prior_water_eye_only_display_px2':Polygon(prior_pixels).area,
            'sensitivity_diagnostic':test_camera(ROOF,FRAME,water,Polygon(prior_pixels)),'camera_confirmed_water_km2':0,
            'independent_score_area_km2':0}


if __name__=='__main__':
    from argparse import ArgumentParser
    from hashlib import sha256
    parser=ArgumentParser()
    parser.add_argument('--existing-tile',type=Path)
    parser.add_argument('--output',type=Path,default=HERE/'receipt.json')
    args=parser.parse_args()
    sources=json.loads((HERE/'source_receipt.json').read_text(encoding='utf-8'))
    tile=sources['public_LoD2_tile']
    if args.existing_tile:
        xml=args.existing_tile.read_bytes()
    else:
        import requests
        with requests.Session() as session:
            session.auth=lambda request:request
            with session.get(tile['url'],stream=True,timeout=(8,25)) as response:
                assert response.status_code==200
                xml=response.raw.read(tile['max_bytes'],decode_content=True)
    assert len(xml)==tile['bytes'] and sha256(xml).hexdigest()==tile['sha256']
    prior=json.loads((PARENT/'kiel_a9f3_optical_geometry'/'receipt.json').read_text(encoding='utf-8'))
    report={'sources':{'archive_av1_sha256':sources['camera']['AV1_read']['sha256'],
                       'orthophoto_sha256':sources['orthophoto']['sha256'],
                       'LoD2_tile_sha256':tile['sha256']},'assessment':assess(xml,prior)}
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report['assessment'],indent=2))
